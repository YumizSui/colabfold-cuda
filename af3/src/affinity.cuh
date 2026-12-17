#pragma once
#include <string>
#include <vector>

// Device inputs except for the representative coordinates and ligand flags.
void boltzAffinity(const std::string& weights, const std::string& output,
                   const float* pair, const float* target, const std::vector<float>& xyz,
                   const std::vector<int>& ligand, int sample, double iptm, bool dump);
