// registers a blob image to a copy moved by a known transform, starting from a rotated guess; prints the mean point error left
#include "itkCenteredAffineTransform.h"
#include "itkCenteredEuler3DTransform.h"
#include "itkComposeScaleSkewVersor3DTransform.h"
#include "itkEuler3DTransform.h"
#include "itkAffineTransform.h"
#include "itkImageRegistrationMethodv4.h"
#include "itkMeanSquaresImageToImageMetricv4.h"
#include "itkConjugateGradientLineSearchOptimizerv4.h"
#include "itkRegularStepGradientDescentOptimizerv4.h"
#include "itkRegistrationParameterScalesFromPhysicalShift.h"
#include "itkImageRegionIteratorWithIndex.h"
#include <random>
#include <cstdio>
using I=itk::Image<float,3>; using P=itk::Point<double,3>;
template<class T> void go(const char*nm,unsigned nrot){ std::mt19937 g(4); auto U=[&](double a,double b){return a+(b-a)*(g()%100000)/1e5;};
  double sum0=0,sum1=0,worst=0; int its=0,ok=0; const int N=6;
  for(int rep=0;rep<N;++rep){ struct B{P c;double s,a;}; std::vector<B> bl; for(int i=0;i<14;++i){ B b; for(int d=0;d<3;++d) b.c[d]=U(45,145); b.s=U(8,18); b.a=U(60,200); bl.push_back(b);} 
    auto tr=itk::Euler3DTransform<double>::New(); P c; c.Fill(95); tr->SetCenter(c); tr->SetRotation(U(-.2,.2),U(-.2,.2),U(-.2,.2)); itk::Vector<double,3> t; for(int d=0;d<3;++d) t[d]=U(-8,8); tr->SetTranslation(t);
    auto mk=[&](bool mv){ auto im=I::New(); I::SizeType s; s.Fill(48); im->SetRegions(s); double sp[3]={4,4,4}; im->SetSpacing(sp); im->Allocate(); for(itk::ImageRegionIteratorWithIndex<I> it(im,s);!it.IsAtEnd();++it){ P p; im->TransformIndexToPhysicalPoint(it.GetIndex(),p); if(!mv) p=tr->TransformPoint(p); double v=0; for(auto&b:bl) v+=b.a*std::exp(-p.SquaredEuclideanDistanceTo(b.c)/(2*b.s*b.s)); it.Set(float(v)); } return im; };
    auto fx=mk(false),mo=mk(true); auto T0=T::New(); auto par=T0->GetParameters(); T0->SetIdentity(); if constexpr(T::ParametersDimension==9||T::ParametersDimension==15){ par=T0->GetParameters(); for(int d=0;d<3;++d) par[T::ParametersDimension-6+d]=95; T0->SetParameters(par);} else T0->SetCenter(c);
    using M=itk::MeanSquaresImageToImageMetricv4<I,I>; auto m=M::New(); using R=itk::ImageRegistrationMethodv4<I,I,T>; auto r=R::New(); using S=itk::RegistrationParameterScalesFromPhysicalShift<M>; auto sc=S::New(); sc->SetMetric(m);
    auto o=itk::RegularStepGradientDescentOptimizerv4<double>::New(); o->SetNumberOfIterations(300); o->SetLearningRate(4); o->SetMinimumStepLength(1e-3); o->SetRelaxationFactor(.6); o->SetScalesEstimator(sc); o->SetDoEstimateLearningRateOnce(false); o->SetDoEstimateLearningRateAtEachIteration(false);
    r->SetFixedImage(fx); r->SetMovingImage(mo); r->SetMetric(m); r->SetOptimizer(o); r->SetInitialTransform(T0); r->InPlaceOn(); r->SetNumberOfLevels(1); typename R::ShrinkFactorsArrayType sf(1); sf.Fill(1); r->SetShrinkFactorsPerLevel(sf); typename R::SmoothingSigmasArrayType sg(1); sg.Fill(0); r->SetSmoothingSigmasPerLevel(sg);
    double e0=0,e1=0; int n=0; auto er=[&](){ double e=0; n=0; for(int x=50;x<=140;x+=30) for(int y=50;y<=140;y+=30) for(int z=50;z<=140;z+=30){ P p; p[0]=x;p[1]=y;p[2]=z; e+=T0->TransformPoint(p).EuclideanDistanceTo(tr->TransformPoint(p)); ++n;} return e/n; };
    e0=er(); try{ r->Update(); e1=er(); }catch(itk::ExceptionObject&x){ e1=-1; std::printf("CASE exc %.90s\n",x.GetDescription()); }
    sum0+=e0; sum1+=e1; worst=std::max(worst,e1); its+=o->GetCurrentIteration(); ok+=e1>=0&&e1<0.5; }
  std::printf("CASE reg %-34s start %.2f mm, end mean %.3f worst %.3f mm, below 0.5 mm %d of %d, iterations %d\n",nm,sum0/N,sum1/N,worst,ok,N,its/N); }
int main(){ go<itk::CenteredAffineTransform<double,3>>("CenteredAffine",9); go<itk::CenteredEuler3DTransform<double>>("CenteredEuler3D",3); go<itk::ComposeScaleSkewVersor3DTransform<double>>("ComposeScaleSkewVersor3D",3); go<itk::AffineTransform<double,3>>("Affine (control)",9); go<itk::Euler3DTransform<double>>("Euler3D (control)",3); }
