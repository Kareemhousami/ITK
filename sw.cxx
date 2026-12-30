// writing in pieces, pasting a region and reading in pieces must give the same file content as one step
#include "itkImageFileReader.h"
#include "itkImageFileWriter.h"
#include "itkImageRegionIteratorWithIndex.h"
#include "itkVectorImage.h"
#include "itkRGBPixel.h"
#include "itkRGBAPixel.h"
#include "itkVector.h"
#include "itkSymmetricSecondRankTensor.h"
#include "itkStreamingImageFilter.h"
#include "itkImageIOFactory.h"
#include "itkVersion.h"
#include <map>
#include <set>
#include <random>
#include <cstdio>
#include <filesystem>
#include <sys/wait.h>
#include <unistd.h>
template<class T> struct N{ static constexpr unsigned n=1; static void set(T&p,unsigned,std::mt19937&g){ if constexpr(std::is_floating_point_v<T>) p=T(g()%100000)/8; else p=static_cast<T>(g()); } static bool eq(const T&a,const T&b){return a==b;} };
template<class C,unsigned K,template<class,unsigned>class V> struct NV{};
template<class P,unsigned K> struct NA{ static constexpr unsigned n=K; static void set(P&p,unsigned,std::mt19937&g){ for(unsigned i=0;i<K;++i){ using C=std::decay_t<decltype(p[0])>; if constexpr(std::is_floating_point_v<C>) p[i]=C(g()%100000)/8; else p[i]=static_cast<C>(g()); } } static bool eq(const P&a,const P&b){ for(unsigned i=0;i<K;++i) if(a[i]!=b[i]) return false; return true; } };
template<> struct N<itk::RGBPixel<unsigned char>>:NA<itk::RGBPixel<unsigned char>,3>{}; template<> struct N<itk::RGBPixel<unsigned short>>:NA<itk::RGBPixel<unsigned short>,3>{}; template<> struct N<itk::RGBAPixel<unsigned char>>:NA<itk::RGBAPixel<unsigned char>,4>{}; template<> struct N<itk::Vector<float,3>>:NA<itk::Vector<float,3>,3>{}; template<> struct N<itk::Vector<double,2>>:NA<itk::Vector<double,2>,2>{}; template<> struct N<itk::SymmetricSecondRankTensor<float,3>>:NA<itk::SymmetricSecondRankTensor<float,3>,6>{};
template<> struct N<std::complex<float>>{ using P=std::complex<float>; static constexpr unsigned n=2; static void set(P&p,unsigned,std::mt19937&g){ p=P(g()%1000/8.f,g()%1000/8.f);} static bool eq(const P&a,const P&b){return a==b;} };
template<class P,unsigned D> int one(std::string ex,bool cz,int mode,int div,bool big){
  using I=itk::Image<P,D>; std::mt19937 g(7); auto im=I::New(); typename I::SizeType s; unsigned S[4]={7,6,5,4}; for(unsigned d=0;d<D;++d) s[d]=S[d]; im->SetRegions(s); im->Allocate(); typename I::SpacingType sp; for(unsigned d=0;d<D;++d) sp[d]=.5+.25*d; im->SetSpacing(sp);
  itk::ImageRegionIteratorWithIndex<I> it(im,s); for(;!it.IsAtEnd();++it){ P p{}; N<P>::set(p,0,g); it.Set(p); }
  std::string f="x."+ex; for(auto e:{ex.c_str(),"raw","zraw","img","hdr","raw.gz","img.gz"}) std::filesystem::remove("x."+std::string(e));
  auto mk=[&]{ auto io=itk::ImageIOFactory::CreateImageIO(f.c_str(),itk::IOFileModeEnum::WriteMode); if(io&&big) io->SetByteOrderToBigEndian(); return io; };
  auto w=itk::ImageFileWriter<I>::New(); auto io=mk(); if(!io) return 10; w->SetImageIO(io); w->SetFileName(f); w->SetInput(im); w->SetUseCompression(cz);
  auto ex_=im; bool can=false;
  try{
    if(mode==0){ w->SetNumberOfStreamDivisions(div); w->Update(); can=io->CanStreamWrite(); if(div>1&&!can) return 11; }
    if(mode==1){ // paste
      auto b=I::New(); b->SetRegions(s); b->Allocate(); b->SetSpacing(sp); itk::ImageRegionIteratorWithIndex<I> k(b,s); for(;!k.IsAtEnd();++k){ P p{}; N<P>::set(p,0,g); k.Set(p); }
      w->SetInput(b); w->Update(); if(!io->CanStreamWrite()) return 11;
      typename I::RegionType r; for(unsigned d=0;d<D;++d){ r.SetIndex(d,1+(d==div%D?1:0)); r.SetSize(d,s[d]-2-(d==div%D?1:0)); }
      itk::ImageIORegion ir(D); for(unsigned d=0;d<D;++d){ ir.SetIndex(d,r.GetIndex(d)); ir.SetSize(d,r.GetSize(d)); }
      auto w2=itk::ImageFileWriter<I>::New(); w2->SetImageIO(mk()); w2->SetFileName(f); w2->SetInput(im); w2->SetUseCompression(cz); w2->SetIORegion(ir); w2->SetNumberOfStreamDivisions(div); w2->Update();
      for(k.GoToBegin();!k.IsAtEnd();++k) if(r.IsInside(k.GetIndex())) k.Set(im->GetPixel(k.GetIndex())); ex_=b; }
    if(mode==2) w->Update();
  }catch(itk::ExceptionObject&e){ std::string m=e.GetDescription(); if(div==1&&mode==0) return 10; std::printf("[%s]",m.substr(0,90).c_str()); return mode==1?12:3; }
  try{ auto r=itk::ImageFileReader<I>::New(); r->SetFileName(f); typename I::Pointer o; if(mode==2){ auto st=itk::StreamingImageFilter<I,I>::New(); st->SetInput(r->GetOutput()); st->SetNumberOfStreamDivisions(div); st->Update(); o=st->GetOutput(); } else { r->Update(); o=r->GetOutput(); }
    if(o->GetLargestPossibleRegion().GetSize()!=s) return 13; long bad=0,n=0; itk::ImageRegionIteratorWithIndex<I> k(o,s); for(;!k.IsAtEnd();++k,++n) if(!N<P>::eq(k.Get(),ex_->GetPixel(k.GetIndex()))) ++bad; if(bad){ std::printf("[%ld/%ld wrong]",bad,n); return 2; } for(unsigned d=0;d<D;++d) if(std::fabs(o->GetSpacing()[d]-sp[d])>1e-5&&mode!=9) return 14;
  }catch(itk::ExceptionObject&e){ std::printf("[%s]",std::string(e.GetDescription()).substr(0,90).c_str()); return 4; }
  return 0; }
std::map<std::string,std::map<std::string,int>> R;
template<class P,unsigned D> void run(const char*pn){
  for(std::string ex:{"mha","mhd","nrrd","nhdr","vtk","mrc","h5","tif","nii","nii.gz","hdr","gipl","gipl.gz","spr","j2k","jp2","png","bmp","jpg"}) for(bool cz:{false,true}) for(bool big:{false,true}) { bool base=true; for(int mode:{0,1,2}) for(int div:{1,2,3,7}){ if(!base) continue; if(mode==2&&div==1) continue; int fd[2]; if(pipe(fd)) return; std::fflush(stdout); pid_t p=fork(); if(!p){ dup2(fd[1],1); alarm(20); int e=one<P,D>(ex,cz,mode,div,big); std::fflush(stdout); _exit(e);} close(fd[1]); std::string t; char c[200]; ssize_t n; while((n=read(fd[0],c,200))>0) t.append(c,n); close(fd[0]); int st; waitpid(p,&st,0); int e=WIFSIGNALED(st)?100+WTERMSIG(st):WEXITSTATUS(st);
      if(mode==0&&div==1&&e){ base=false; if(e!=10&&ex!="jpg") R[ex+" plain write/read code "+std::to_string(e)+" "+t][std::string(pn)+std::to_string(D)+(cz?"z":"")+(big?" BE":"")]++; continue; }
      if(e&&e!=11&&e!=10&&!(e==14)) R[ex+(mode==0?" STREAMED WRITE":mode==1?" PASTE":" STREAMED READ")+" code "+std::to_string(e)+" "+(e==2?"wrong":t)][std::string(pn)+std::to_string(D)+(cz?"z":"")+(big?" BE":"")+" div"+std::to_string(div)+(e==2?t:"")]++; else if(e==0&&div>1) R["ok: "+ex+(mode==0?" streamed write":mode==1?" paste":" streamed read")]["n"]++; } } }
template<class P> void all(const char*n){ run<P,2>(n); run<P,3>(n); run<P,4>(n); }
int main(){ itk::Object::GlobalWarningDisplayOff(); std::printf("CASE ITK %s\n",itk::Version::GetITKVersion());
 all<unsigned char>("uc"); all<signed char>("sc"); all<short>("s"); all<unsigned short>("us"); all<int>("i"); all<unsigned>("ui"); all<long long>("ll"); all<unsigned long long>("ull"); all<float>("f"); all<double>("d"); all<itk::RGBPixel<unsigned char>>("rgb"); all<itk::RGBPixel<unsigned short>>("rgb16"); all<itk::RGBAPixel<unsigned char>>("rgba"); all<itk::Vector<float,3>>("vec3f"); all<itk::Vector<double,2>>("vec2d"); all<itk::SymmetricSecondRankTensor<float,3>>("tensor"); all<std::complex<float>>("cplx");
 for(auto&a:R){ std::printf("CASE %s |",a.first.c_str()); int k=0,t=0; for(auto&b:a.second){ t+=b.second; if(k++<9) std::printf(" %s",b.first.c_str()); } std::printf(" | %d\n",t); } }
