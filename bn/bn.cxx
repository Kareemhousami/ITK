#include "itkImageFileReader.h"
#include "itkImageFileWriter.h"
#include "itkImageRegionIterator.h"
#include "itkMetaImageIO.h"
#include "itkNrrdImageIO.h"
#include <sys/resource.h>
#include <chrono>
#include <iostream>
using I = itk::Image<unsigned short, 3>;
int main(int c, char ** v)
{
  const std::string f = v[2]; const bool nrrd = f.find(".nrrd") != std::string::npos;
  itk::ImageIOBase::Pointer io; if (nrrd) io = itk::NrrdImageIO::New(); else io = itk::MetaImageIO::New();
  if (v[1][0] == 'w') { auto im = I::New(); I::SizeType s; s.Fill(256); im->SetRegions(s); im->Allocate(); unsigned k = 7;
    for (itk::ImageRegionIterator<I> i(im, im->GetLargestPossibleRegion()); !i.IsAtEnd(); ++i) i.Set((k = k * 1103515245 + 12345) >> 16);
    auto w = itk::ImageFileWriter<I>::New(); w->SetImageIO(io); w->SetFileName(f); w->SetInput(im); w->Update(); return 0; }
  const unsigned n = atoi(v[3]); double best = 1e9; unsigned long sum = 0;
  for (int r = 0; r < 15; ++r) { auto t = std::chrono::steady_clock::now();
    auto rd = itk::ImageFileReader<I>::New(); rd->SetImageIO(io); rd->SetFileName(f); rd->UpdateOutputInformation();
    I::RegionType g; I::IndexType x; x.Fill(n == 256 ? 0 : 60); I::SizeType s; s.Fill(n); g.SetIndex(x); g.SetSize(s);
    rd->GetOutput()->SetRequestedRegion(g); rd->Update();
    best = std::min(best, std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t).count());
    sum = 0; for (itk::ImageRegionIterator<I> i(rd->GetOutput(), g); !i.IsAtEnd(); ++i) sum = sum * 31 + i.Get(); }
  rusage u; getrusage(RUSAGE_SELF, &u);
  std::cout << "CASE " << (nrrd ? "nrrd " : "mha ") << n << "^3 " << best << " ms, peak " << u.ru_maxrss / 1024 << " MB, sum " << sum << "\n";
}
