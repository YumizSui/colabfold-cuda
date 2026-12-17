// Boltz 2.2.1 affinity inference. All tensors row major, no token padding.
#include "affinity.cuh"
#include <cuda_runtime.h>
#include <cublas_v2.h>
#include <cmath>
#include <fstream>
#include <iomanip>
#include <stdexcept>
#include <map>

namespace {
using std::string;
constexpr int C = 128;
void check(cudaError_t e) {
    if (e != cudaSuccess) throw std::runtime_error(cudaGetErrorString(e));
}
void blas(cublasStatus_t e) {
    if (e != CUBLAS_STATUS_SUCCESS) throw std::runtime_error("cuBLAS " + std::to_string(int(e)));
}
struct Buffer {
    float *p = nullptr;
    Buffer() = default;
    Buffer(const Buffer&) = delete;
    ~Buffer() { cudaFree(p); }
    float* allocate(size_t n) {
        check(cudaMalloc(&p,n*sizeof(float)));
        return p;
    }
};
struct Handle {
    cublasHandle_t h;
    Handle() { blas(cublasCreate(&h)); blas(cublasSetStream(h,cudaStreamPerThread)); }
    ~Handle() { cublasDestroy(h); }
};

__global__ void norm(const float* x, const float* w, const float* b, float* y) {
    __shared__ float a[256];
    int i=threadIdx.x, j=blockIdx.x*blockDim.x+i;
    float v=x[j];
    a[i]=v;
    for (int d=blockDim.x/2; d; d/=2) {
        __syncthreads();
        if (i<d) a[i]+=a[i+d];
    }
    __syncthreads();
    v-=a[0]/blockDim.x;
    __syncthreads();
    a[i]=v*v;
    for (int d=blockDim.x/2; d; d/=2) {
        __syncthreads();
        if (i<d) a[i]+=a[i+d];
    }
    __syncthreads();
    y[j]=v*rsqrtf(a[0]/blockDim.x+1e-5f)*w[i]+b[i];
}
__global__ void gate(float* a, const float* b, bool glu, float* residual) {
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    float y=a[i]/(1+expf(-(glu?a[i]:b[i])));
    if (glu) y*=b[i];
    if (residual) residual[i]+=y;
    else a[i]=y;
}
__global__ void addBias(float* x, const float* b, bool relu) {
    int i=threadIdx.x;
    float y=x[i]+b[i];
    x[i]=relu ? fmaxf(y,0.f) : y;
}
__global__ void masked(const float* pair, const float* lig, int n, float* z) {
    int p=blockIdx.x, i=p*C+threadIdx.x;
    z[i]=(lig[p/n] || lig[p%n]) ? pair[i] : 0.f;
}
__global__ void condition(float* z, const float* left, const float* right,
                          const float* xyz, const float* edges, const float* emb,
                          int n, float* cat) {
    int p=blockIdx.x, i=p/n, j=p%n, c=threadIdx.x;
    float d=0;
    for (int k=0;k<3;++k) {
        float v=xyz[3*i+k]-xyz[3*j+k];
        d+=v*v;
    }
    d=sqrtf(d);
    int bin=0;
    while (bin<63 && d>edges[bin]) ++bin;
    float val=z[p*C+c]+left[i*C+c]+right[j*C+c];
    z[p*C+c]=cat[2*p*C+c]=val;
    cat[(2*p+1)*C+c]=emb[bin*C+c];
}
__global__ void split(const float* x, const float* lig, int n, float* a, float* b) {
    int p=blockIdx.x, c=threadIdx.x, i=c*n*n+p;
    bool on=lig[p/n] || lig[p%n];
    a[i]=on ? x[2*p*C+c] : 0;
    b[i]=on ? x[(2*p+1)*C+c] : 0;
}
__global__ void merge(const float* x, int rows, float* out) {
    int p=blockIdx.x, c=threadIdx.x;
    out[p*C+c]=x[c*rows+p];
}

// One warp per query/head. Each lane owns one channel of the 32-wide head.
// Ending-node attention transposes both the token axes and the learned bias.
__global__ void attend(const float* q,const float* k,const float* v,const float* bias,
                       const float* lig,int n,bool end,float* y) {
    int task=blockIdx.x*4+threadIdx.x/32, h=task%4, p=task/4;
    int a=end?p%n:p/n, b=end?p/n:p%n, c=h*32+threadIdx.x%32;
    float query=q[p*C+c]*0.1767766952966369f;
    float top=-INFINITY, den=0, sum=0;
    for (int r=0;r<n;++r) {
        if (!lig[a] && !lig[r]) continue;
        int key=end?r*n+a:a*n+r;
        float score=query*k[key*C+c];
        for (int d=16;d;d/=2) score+=__shfl_xor_sync(0xffffffff,score,d);
        score+=bias[(end?r*n+b:b*n+r)*4+h];
        float next=fmaxf(top,score), f=expf(top-next), g=expf(score-next);
        sum=sum*f+g*v[key*C+c];
        den=den*f+g;
        top=next;
    }
    y[p*C+c]=sum/den;
}
__global__ void pool(const float* z, const float* lig,int n,float* out) {
    int c=threadIdx.x, count=0;
    double sum=0;
    for(int p=0;p<n*n;++p) if(p/n!=p%n && (lig[p/n] || lig[p%n])) {
        sum+=z[p*C+c]; ++count;
    }
    out[c]=float(sum/count);
}
struct Net {
    Handle handle;
    std::map<string,Buffer> weights;
    std::map<string,int> sizes;
    Buffer storage;
    int n, rows;
    float *z,*x,*a,*b,*d,*e,*f,*g,*lig,*xyz;
    string prefix;
    explicit Net(const string& path) {
        std::ifstream file(path,std::ios::binary);
        string line,key;
        if (!std::getline(file,line) || line!="B2AF1") throw std::runtime_error("invalid weight file");
        size_t total=0;
        while (std::getline(file,key,' ')) {
            if (!std::getline(file,line)) throw std::runtime_error("missing tensor length");
            int len=std::stoi(line);
            if (len<1 || len>262144 || (total+=len)>32000000 || sizes.count(key))
                throw std::runtime_error("invalid tensor "+key);
            std::vector<float> data(len);
            if (!file.read(reinterpret_cast<char*>(data.data()),len*4)) throw std::runtime_error("truncated "+key);
            check(cudaMemcpy(weights[key].allocate(len),data.data(),len*4,cudaMemcpyHostToDevice));
            sizes[key]=len;
        }
        storage.allocate(13*256*256*C+4*256);
    }
    void resize(int count) {
        if (count<2 || count>256) throw std::runtime_error("invalid pocket size");
        n=count; rows=n*n;
        int m=rows*C;
        z=storage.p;
        x=z+m; a=x+2*m; b=a+4*m; d=b+4*m; e=d+m;
        f=a+m; g=b+m; lig=e+m; xyz=lig+n;
    }
    float* w(const string& name,int size) {
        if (sizes[prefix+name]!=size) throw std::runtime_error("wrong or missing "+prefix+name);
        return weights.at(prefix+name).p;
    }
    void linear(const string& k,const float* src,float* dst,int in=C,int out=C,int r=0,float beta=0) {
        float alpha=1;
        blas(cublasSgemm(handle.h,CUBLAS_OP_T,CUBLAS_OP_N,out,r?r:rows,in,&alpha,
                         w(k+".weight",in*out),in,src,in,&beta,dst,out));
    }
    void ln(const string& k,const float* src,float* dst,int width=C) {
        norm<<<rows,width>>>(src,w(k+".weight",width),w(k+".bias",width),dst);
    }
    void transition(const string& k,float* state,int width) {
        ln(k+".norm",state,d);
        linear(k+".fc1",d,a,C,width);
        linear(k+".fc2",d,b,C,width);
        gate<<<rows,width>>>(a,b,true,nullptr);
        linear(k+".fc3",a,state,width,C,rows,1);
    }
    void triangle(const string& k,bool incoming) {
        ln(k+".norm_in",z,x);
        linear(k+".p_in",x,a,C,2*C);
        linear(k+".g_in",x,b,C,2*C);
        gate<<<rows,2*C>>>(a,b,false,nullptr);
        split<<<rows,C>>>(a,lig,n,d,e);
        float one=1,zero=0;
        // Column-major views of row-major channels. Write (A B^T)^T or (A^T B)^T.
        blas(cublasSgemmStridedBatched(handle.h,incoming?CUBLAS_OP_N:CUBLAS_OP_T,
            incoming?CUBLAS_OP_T:CUBLAS_OP_N,n,n,n,&one,e,n,rows,d,n,rows,&zero,a,n,rows,C));
        merge<<<rows,C>>>(a,rows,b);
        ln(k+".norm_out",b,d);
        linear(k+".p_out",d,a);
        linear(k+".g_out",x,b);
        gate<<<rows,C>>>(a,b,false,z);
    }
    void attention(const string& k,bool end) {
        ln(k+".layer_norm",z,x);
        linear(k+".linear",x,d,C,4);
        linear(k+".mha.linear_q",x,a);
        linear(k+".mha.linear_k",x,b);
        linear(k+".mha.linear_v",x,f);
        attend<<<rows,128>>>(a,b,f,d,lig,n,end,e);
        linear(k+".mha.linear_g",x,g);
        gate<<<rows,C>>>(e,g,false,nullptr);
        linear(k+".mha.linear_o",e,z,C,C,rows,1);
    }
    void dense(string k,float* src,float* dst,int in,int out,bool relu=true) {
        k="affinity_heads."+k;
        linear(k,src,dst,in,out,1);
        addBias<<<1,out>>>(dst,w(k+".bias",out),relu);
    }
    float predict(const string& k,bool score) {
        dense(k+".0",d,a,384,384);
        dense(k+".2",a,b,384,384);
        dense(k+".4",b,a,384,1,false);
        if(score) dense("to_affinity_logits_binary",a,b,1,1,false);
        float y;
        check(cudaMemcpy(&y,score?b:a,4,cudaMemcpyDeviceToHost));
        if (!std::isfinite(y)) throw std::runtime_error("nonfinite prediction");
        return score ? 1.f/(1.f+std::exp(-y)) : y;
    }
    void run(int model,const float* pair,const float* target,float& value,float& probability) {
        prefix="affinity_module"+std::to_string(model)+".";
        masked<<<rows,C>>>(pair,lig,n,x);
        ln("z_norm",x,a);
        linear("z_linear",a,z);
        linear("s_to_z_prod_in1",target,a,384,C,n);
        linear("s_to_z_prod_in2",target,b,384,C,n);
        condition<<<rows,C>>>(z,a,b,xyz,w("boundaries",63),w("dist_bin_pairwise_embed.weight",64*C),n,x);
        ln("pairwise_conditioner.dim_pairwise_init_proj.0",x,a,2*C);
        linear("pairwise_conditioner.dim_pairwise_init_proj.1",a,x,2*C,C);
        for(int i=0;i<2;++i) transition("pairwise_conditioner.transitions."+std::to_string(i),x,2*C);
        blas(cublasSaxpy(handle.h,rows*C,&one,x,1,z,1));
        for(int i=0;i<(model==1?8:4);++i) {
            string k="pairformer_stack.layers."+std::to_string(i)+".";
            triangle(k+"tri_mul_out",false);
            triangle(k+"tri_mul_in",true);
            attention(k+"tri_att_start",false);
            attention(k+"tri_att_end",true);
            transition(k+"transition_z",z,4*C);
        }
        pool<<<1,C>>>(z,lig,n,a);
        dense("affinity_out_mlp.0",a,b,C,C);
        dense("affinity_out_mlp.2",b,d,C,384);
        value=predict("to_affinity_pred_value",false);
        probability=predict("to_affinity_pred_score",true);
    }
    const float one=1.f;
};
} // namespace

void boltzAffinity(const string& path,const string& output,const float* pair,const float* target,
                   const std::vector<float>& xyz,const std::vector<int>& ligand,int sample,double iptm,bool dump) {
    int n=ligand.size();
    // One checkpoint per process. The server handles one fold at a time.
    static const string checkpoint=path;
    if (path!=checkpoint) throw std::runtime_error("restart the server to change affinity weights");
    static Net net(path);
    net.resize(n);
    std::vector<float> flags(ligand.begin(),ligand.end());
    check(cudaMemcpy(net.lig,flags.data(),4*n,cudaMemcpyHostToDevice));
    check(cudaMemcpy(net.xyz,xyz.data(),12*n,cudaMemcpyHostToDevice));
    if (dump) {
        std::ofstream stream(output+".inputs",std::ios::binary);
        stream.exceptions(std::ios::failbit|std::ios::badbit);
        auto save=[&](const float* src,int count) {
            std::vector<float> data(count);
            check(cudaMemcpy(data.data(),src,count*4,cudaMemcpyDeviceToHost));
            stream.write(reinterpret_cast<char*>(data.data()),count*4);
        };
        save(net.lig,n); save(net.xyz,3*n); save(target,n*384); save(pair,n*n*C);
        stream.close();
    }
    float v[2],p[2];
    for(int i=0;i<2;++i) net.run(i+1,pair,target,v[i],p[i]);
    check(cudaGetLastError());
    std::ofstream file(output);
    file.exceptions(std::ios::failbit|std::ios::badbit);
    file<<std::setprecision(10)<<"{\n  \"tokens\": "<<n<<", \"sample\": "<<sample<<", \"iptm\": "<<iptm
        <<",\n  \"affinity_pred_value\": "<<(v[0]+v[1])/2<<", \"affinity_probability_binary\": "<<(p[0]+p[1])/2;
    for(int i=0;i<2;++i)
        file<<",\n  \"affinity_pred_value"<<i+1<<"\": "<<v[i]<<", \"affinity_probability_binary"<<i+1<<"\": "<<p[i];
    file<<"\n}\n";
    file.close();
}
