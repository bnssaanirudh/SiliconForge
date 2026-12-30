#include "binary_model.hpp"
#include <openssl/sha.h>
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <limits>
#include <stdexcept>
#include <string>
namespace sf {
namespace {
constexpr std::size_t prefix=96,desc=40,n=10,header=prefix+desc*n;
constexpr std::array<std::array<unsigned,3>,n> dims={{{9,0,0},{9,0,0},{16,9,3},{16,0,0},{6,16,0},{6,0,0},{32,16,3},{32,0,0},{6,32,0},{6,0,0}}};
constexpr std::array<const char*,n> names={"mean","scale","conv1.weight","conv1.bias","shallow.weight","shallow.bias","conv2.weight","conv2.bias","deep.weight","deep.bias"};
unsigned u32(const unsigned char* p){return unsigned(p[0])|(unsigned(p[1])<<8)|(unsigned(p[2])<<16)|(unsigned(p[3])<<24);}
void exact(std::istream& in,unsigned char* p,std::size_t size){if(!in.read(reinterpret_cast<char*>(p),static_cast<std::streamsize>(size)))throw std::runtime_error("truncated binary model");}
void require(bool b){if(!b)throw std::runtime_error("invalid binary model");}
}
std::array<std::vector<float>,10> read_binary_model(std::istream& in){
    static_assert(sizeof(float)==4&&std::numeric_limits<float>::is_iec559);
    std::array<unsigned char,header> h{};exact(in,h.data(),h.size());
    require(std::memcmp(h.data(),"SFBIN1\0\0",8)==0&&u32(h.data()+8)==1&&u32(h.data()+12)==header&&u32(h.data()+16)==n&&u32(h.data()+20)==1&&u32(h.data()+24)==1);
    const auto bytes=u32(h.data()+28);require(bytes==9336); // exact fixed graph payload, bounded before allocation
    std::array<unsigned char,32> expect{}, actual{};std::copy_n(h.data()+64,32,expect.data());
    std::fill_n(h.data()+64,32,0);SHA256(h.data(),h.size(),actual.data());require(actual==expect);
    std::size_t offset=0;std::array<std::vector<float>,n> arrays;
    for(std::size_t i=0;i<n;++i){
        const auto* p=h.data()+prefix+i*desc;std::array<char,16> name{};std::memcpy(name.data(),names[i],std::strlen(names[i]));require(std::memcmp(p,name.data(),16)==0);
        unsigned rank=0,count=1;for(std::size_t j=0;j<3;++j){auto d=dims[i][j];require(u32(p+20+4*j)==d);if(d){++rank;count*=d;}}
        require(u32(p+16)==rank&&u32(p+32)==offset&&u32(p+36)==count);
        require(offset+count*4<=bytes);arrays[i].resize(count);offset+=count*4;
    }
    require(offset==bytes);
    std::vector<unsigned char> payload(bytes);exact(in,payload.data(),bytes);require(in.peek()==std::char_traits<char>::eof()&&!in.bad());
    SHA256(payload.data(),payload.size(),actual.data());require(std::equal(actual.begin(),actual.end(),h.data()+32));
    offset=0;for(auto& a:arrays)for(float& x:a){auto bits=u32(payload.data()+offset);std::memcpy(&x,&bits,4);require(std::isfinite(x));offset+=4;}
    for(float x:arrays[1])require(x>0);
    return arrays;
}
}
