#pragma once
#include <charconv>
#include <cmath>
#include <filesystem>
#include <istream>
#include <locale>
#include <stdexcept>
#include <string>
#include <string_view>
namespace sf {
inline constexpr std::uintmax_t model_limit=1024*1024,window_limit=128*1024,workload_limit=128*1024*1024;
inline void bounded_file(const std::string& path,std::uintmax_t limit){
    std::error_code ec;
    if(!std::filesystem::is_regular_file(path,ec)||ec)throw std::runtime_error("input file unavailable");
    auto n=std::filesystem::file_size(path,ec);
    if(ec||n>limit)throw std::runtime_error("input file size limit");
}
inline std::string token(std::istream& in){
    std::string s;in.width(129);
    if(!(in>>s)||s.size()>128)throw std::runtime_error("invalid or missing token");
    return s;
}
template<class F> F decimal(std::string_view s){
    if(s.empty()||s.size()>128)throw std::runtime_error("invalid decimal");
    std::size_t i=0;if(s[i]=='+'||s[i]=='-')++i;
    auto digits=[&]{std::size_t n=0;while(i<s.size()&&s[i]>='0'&&s[i]<='9'){++i;++n;}return n;};
    auto n=digits();if(i<s.size()&&s[i]=='.'){++i;n+=digits();}
    if(!n)throw std::runtime_error("invalid decimal");
    if(i<s.size()&&(s[i]=='e'||s[i]=='E')){++i;if(i<s.size()&&(s[i]=='+'||s[i]=='-'))++i;if(!digits())throw std::runtime_error("invalid decimal");}
    if(i!=s.size())throw std::runtime_error("invalid decimal");
    if(s.front()=='+')s.remove_prefix(1);
    F v{};auto result=std::from_chars(s.data(),s.data()+s.size(),v,std::chars_format::general);
    if(result.ec!=std::errc{}||result.ptr!=s.data()+s.size()||!std::isfinite(v))throw std::runtime_error("decimal out of range");
    return v;
}
}
