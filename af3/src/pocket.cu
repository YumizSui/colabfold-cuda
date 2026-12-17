// Host controller for two-stage Boltz-2 inference. Fork before any CUDA calls:
// each stage gets an independent instance of the upstream single-fold runtime.
#include <algorithm>
#include <cerrno>
#include <iostream>
#include <numeric>
#include <sys/wait.h>
#include <unistd.h>
#include "../../cpp/featurise/input_files.h"

namespace pocket {
using namespace std;
using lf::Json;
namespace j = lf::input;
namespace fs = std::filesystem;
using Port = int (*)(int,char**,const string&);
void require(bool ok, const string& message) {
  if (!ok) throw runtime_error(message);
}
struct Chain { string id, seq, msa; };
struct Request {
  vector<Chain> proteins;
  Json ligand;
  Json job;
};
string cropMsa(const string& msa,const string& seq,const vector<int>& pos) {
  if (msa.empty()) return "";
  istringstream input(msa);
  string line, row, output;
  int rows=0;
  const bool validateOnly=pos.empty();
  auto finish=[&]() {
    require(!row.empty(),"empty A3M row");
    vector<string> col;
    string insert,aligned;
    for (char a: row) {
      if (a>='a' && a<='z') { insert+=a; continue; }
      require((a>='A' && a<='Z') || a=='-', "unsupported A3M character");
      aligned+=a; if (!validateOnly) col.push_back(insert+a); insert.clear();
    }
    require(aligned.size()==seq.size() && (rows || aligned==seq),"A3M query or width mismatch");
    for (int p:pos) output+=col.at(p-1);
    if (!validateOnly) output+="\n"; ++rows; row.clear();
  };
  bool started=false;
  while (getline(input,line)) {
    if (!line.empty() && line.back()=='\r') line.pop_back();
    if (line.empty()) continue;
    if (line[0]=='>') {
      if (started) finish();
      started=true; if (!validateOnly) output+=line+"\n";
    } else { require(started,"expected inline A3M"); row+=line; }
  }
  require(started,"missing A3M headers"); finish();
  return output;
}
Request validate(Json job) {
  j::keys(job,{"name","dialect","version","modelSeeds","sequences"},"affinity job");
  if (auto d=job.get("dialect")) require(d->s=="alphafold3","expected alphafold3 dialect");
  if (auto v=job.get("version")) require(j::integer(*v,"version",1)<=4,"unsupported job version");
  if (auto s=job.get("modelSeeds")) {
    require(s->isArray() && s->a.size()==1,"exactly one seed required");
    j::integer(s->a[0],"seed");
  }
  Request r;
  auto entries=job.get("sequences");
  require(entries && entries->isArray(),"missing sequences");
  set<string> ids;
  for (auto& entry:entries->a) {
    j::keys(entry,{"protein","ligand"},"chain");
    require(entry.o.size()==1,"one entity type per entry required");
    const auto& body=entry.o.front().second;
    bool protein=entry.o.front().first=="protein";
    auto id=body.get("id");
    require(id,"missing chain ID");
    auto names=id->isArray()?id->a:vector<Json>{*id};
    require(!names.empty(),"empty ID list");
    for (auto& name:names) {
      auto key=j::string(&name,"chain ID");
      require(key.size()==1 && key[0]>='A' && key[0]<='Z' && ids.insert(key).second,
              "expected distinct single-letter uppercase chain IDs");
      if (protein) {
        j::keys(body,{"id","description","sequence","unpairedMsa","pairedMsa","templates","modifications"},"protein");
        for (auto field:{"templates","modifications"}) if (auto v=body.get(field))
          require(v->isArray() && v->a.empty(),string("unsupported nonempty ")+field);
        if (auto m=body.get("pairedMsa")) require(m->isString() && m->s.empty(),"paired MSA unsupported");
        string seq=j::string(body.get("sequence"),"protein sequence");
        require(!seq.empty() && seq.size()<=9999 && seq.find_first_not_of("ACDEFGHIKLMNPQRSTVWY")==string::npos,
                "expected 1..9999 standard protein residues");
        string msa=body.get("unpairedMsa")?j::string(body.get("unpairedMsa"),"unpairedMsa"):"";
        cropMsa(msa,seq,{});
        r.proteins.push_back({key,seq,msa});
      } else {
        j::keys(body,{"id","description","smiles","ccdCodes"},"ligand");
        require(r.ligand.isNull() && names.size()==1,"exactly one ligand copy required");
        auto sm=body.get("smiles"), codes=body.get("ccdCodes");
        require(bool(sm)!=bool(codes),"provide one ligand SMILES or CCD code");
        if (sm) require(sm->isString() && !sm->s.empty() && sm->s.find('.')==string::npos,
                        "expected one connected SMILES");
        if (codes) require(codes->isArray() && codes->a.size()==1 && !codes->a[0].s.empty(),
                           "multi-residue ligand unsupported");
        r.ligand=entry;
      }
    }
  }
  require(!r.proteins.empty() && !r.ligand.isNull(),"missing protein or ligand chain");
  r.job=job;
  return r;
}
struct Token { int ligand,chain,number,atoms; float x,y,z; };
vector<int> select(const vector<Token>& t) {
  vector<int> lig, order(t.size());
  map<int,vector<int>> chains;
  for (int i=0;i<(int)t.size();++i) {
    chains[t[i].chain].push_back(i);
    if (t[i].ligand) lig.push_back(i);
  }
  require(!lig.empty() && lig.size()<=128,"expected 1..128 ligand heavy atoms");
  if (lig.size()>56) cerr<<"Affinity warning: ligand exceeds 56 heavy atoms seen during training\n";
  vector<float> dist(t.size(),INFINITY);
  for (int i=0;i<(int)t.size();++i) for (int k:lig) {
    float x=t[i].x-t[k].x,y=t[i].y-t[k].y,z=t[i].z-t[k].z;
    dist[i]=min(dist[i],sqrtf(x*x+y*y+z*z));
  }
  iota(order.begin(),order.end(),0);
  stable_sort(order.begin(),order.end(),[&](int a,int b){return dist[a]<dist[b];});
  set<int> chosen;
  int atoms=0, protein=0;
  for (int i:order) {
    auto& chain=chains.at(t[i].chain);
    vector<int> group;
    if (chain.size()<=10 || t[i].ligand) group=chain;
    else for (int radius=0;group.size()<10;++radius) {
      group.clear();
      for (int k:chain) if (abs(t[k].number-t[i].number)<=radius) group.push_back(k);
      require(radius<=10,"noncontiguous residue numbering in original sequence");
    }
    int add=0, aa=0, count=0;
    for (int k:group) if (!chosen.count(k)) {
      add+=t[k].atoms; aa+=!t[k].ligand; ++count;
    }
    if (atoms+add>2048 || protein+aa>200 || chosen.size()+count>256) break;
    chosen.insert(group.begin(),group.end()); atoms+=add; protein+=aa;
  }
  require(protein>0 && chosen.size()==protein+lig.size(),"incomplete ligand or empty protein pocket");
  return {chosen.begin(),chosen.end()};
}
Json crop(const Request& r,const string& centers) {
  istringstream input(centers);
  vector<Token> tokens;
  Token t;
  while (input>>t.ligand>>t.chain>>t.number>>t.atoms>>t.x>>t.y>>t.z) {
    require(t.atoms>0 && isfinite(t.x) && isfinite(t.y) && isfinite(t.z),"invalid atom data");
    tokens.push_back(t);
  }
  require(input.eof(),"malformed center data");
  size_t next=0;
  for (size_t i=0;i<r.proteins.size();++i) for (int a=1;a<=(int)r.proteins[i].seq.size();++a) {
    require(next<tokens.size() && !tokens[next].ligand && tokens[next].chain==int(i+1) &&
            tokens[next].number==a,"protein chain mapping mismatch");
    ++next;
  }
  for (;next<tokens.size();++next) require(tokens[next].ligand && tokens[next].atoms==1,
                                           "unsupported ligand tokenization");
  vector<vector<int>> keep(r.proteins.size());
  auto selected=select(tokens);
  for (int k:selected) if (!tokens[k].ligand) keep.at(tokens[k].chain-1).push_back(tokens[k].number);
  Json out=r.job, numbers=j::object(), entries=j::array();
  for (size_t i=0;i<keep.size();++i) if (!keep[i].empty()) {
    auto& c=r.proteins[i];
    string seq; Json indices=j::array(), body=j::object(), entry=j::object();
    for (int a:keep[i]) { seq+=c.seq.at(a-1); indices.a.push_back(j::number(a)); }
    j::field(numbers,c.id)=indices;
    j::field(body,"id")=j::value(c.id); j::field(body,"sequence")=j::value(seq);
    if (!c.msa.empty()) j::field(body,"unpairedMsa")=j::value(cropMsa(c.msa,c.seq,keep[i]));
    j::field(entry,"protein")=body; entries.a.push_back(entry);
  }
  entries.a.push_back(r.ligand);
  j::field(out,"sequences")=entries;
  j::field(out,"residueNumbering")=numbers;
  j::field(out,"modelResidueNumbering")=numbers;
  cout<<"affinity pocket: "<<tokens.size()<<" -> "<<selected.size()<<" tokens, "<<keep.size()
      <<" -> "<<entries.a.size()-1<<" protein chains\n";
  return out;
}
void run(Port port,vector<string> args,const string& centers) {
  vector<char*> av;
  for (auto& a:args) av.push_back(a.data());
  av.push_back(nullptr);
  fflush(nullptr); cout.flush(); cerr.flush();
  pid_t pid=fork();
  require(pid>=0,"cannot fork fold process");
  if (!pid) {
    int code=port(int(args.size()),av.data(),centers);
    cout.flush(); cerr.flush(); fflush(nullptr); _exit(code);
  }
  int status=0;
  pid_t got;
  do { got=waitpid(pid,&status,0); } while (got<0 && errno==EINTR);
  require(got==pid && WIFEXITED(status) && !WEXITSTATUS(status),
          centers.empty()?"affinity fold failed":"full structure fold failed");
}
int launch(int argc,char** argv,Port port) {
  map<string,string> args;
  set<string> flags={"--fast","--exact","--affinity-dump"};
  set<string> options={"--server","--serve","--job","--model","--out","--affinity","--seed","--weights-dir",
                       "--samples","--steps","--recycles","--structure-steps","--structure-recycles"};
  for (int i=1;i<argc;++i) {
    string a=argv[i]; auto eq=a.find('='); string k=a.substr(0,eq);
    require(!args.count(k),"duplicate option "+k);
    if (eq==string::npos) require(flags.count(k),"unsupported option or missing value "+k);
    else require(options.count(k) && eq+1<a.size(),"unsupported or empty option "+k);
    args[k]=eq==string::npos?"":a.substr(eq+1);
  }
  for (const auto& kv:args) require(kv.second.find_first_of("\r\n")==string::npos,"newline in option");
  if (args.count("--serve")) {
    require(args["--model"]=="boltz2" && args.count("--affinity"),"affinity server needs --model=boltz2 and --affinity=FILE");
    for (auto& kv:args) require(kv.first=="--serve" || kv.first=="--model" || kv.first=="--affinity" ||
      kv.first=="--fast" || kv.first=="--exact" || kv.first=="--weights-dir","unsupported server option "+kv.first);
    ifstream input(args["--affinity"],ios::binary);
    string header; getline(input,header);
    require(header=="B2AF1","invalid affinity weights");
    return port(argc,argv,"");
  }
  require(args["--model"]=="boltz2" && args.count("--job") && args.count("--out") && args.count("--affinity"),
          "use --model=boltz2 --job=FILE.json --out=FILE.cif --affinity=WEIGHTS");
  require(!(args.count("--fast") && args.count("--exact")),"conflicting precision flags");
  for (auto k:{"--samples","--steps","--recycles","--structure-steps","--structure-recycles","--seed"})
    if (args.count(k)) {
      auto s=args[k]; require(s.find_first_not_of("0123456789")==string::npos && stoull(s)<=INT32_MAX &&
        (stoull(s)>0 || string(k)=="--seed" || string(k).find("recycles")!=string::npos),"invalid "+string(k));
    }
  string out=args["--out"], side=out+".affinity.json", centers=out+".centers.tsv";
  require(fs::path(out).extension()==".cif","affinity requires .cif output");
  require(!fs::exists(side) && !fs::exists(out),"choose a fresh output path");
  bool served=args.count("--server")!=0;
  if (served) require(args["--affinity"]=="resident","use --affinity=resident with --server");
  else {
  ifstream weights(args["--affinity"],ios::binary);
  string magic; getline(weights,magic);
  require(magic=="B2AF1","invalid affinity weights");
  }
  auto request=validate(j::json(j::read(args["--job"])));
  vector<string> base={argv[0],"--model=boltz2"};
  for (auto k:{"--seed","--weights-dir","--server"}) if (args.count(k)) base.push_back(string(k)+"="+args[k]);
  base.push_back(args.count("--exact")?"--exact":"--fast");
  auto option=[&](string k,string def) { return args.count(k)?args[k]:def; };
  auto full=base;
  full.insert(full.end(),{"--job="+args["--job"],"--out="+out,"--samples=1",
              "--steps="+option("--structure-steps","200"),"--recycles="+option("--structure-recycles","3")});
  if (served) full.push_back("--b2-centers");
  run(port,full,centers);
  auto job=crop(request,j::read(centers));
  string path=out+".pocket.json", folded=out+".pocket.cif";
  j::write(path,j::dump(job));
  auto head=base;
  head.insert(head.end(),{"--job="+path,"--out="+folded,served?string("--b2-score"):"--affinity="+args["--affinity"],
              "--steps="+option("--steps","200"),"--samples="+option("--samples","5"),
              "--recycles="+option("--recycles","5")});
  if (args.count("--affinity-dump")) head.push_back(served?"--b2-dump":"--affinity-dump");
  run(port,head,"");
  string result=folded+".affinity.json";
  if (args.count("--affinity-dump")) fs::rename(result+".inputs",side+".inputs");
  fs::rename(result,side);
  return 0;
}
} // namespace pocket
int affinityPipeline(int argc,char** argv,int (*port)(int,char**,const std::string&)) {
  try { return pocket::launch(argc,argv,port); }
  catch(const std::exception& e) { std::cerr<<"Affinity: "<<e.what()<<"\n"; return 1; }
}
