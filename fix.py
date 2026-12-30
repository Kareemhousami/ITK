import sys
B='I/Modules/Filtering/MathematicalMorphology/include/'
def ed(f,a,b):
    s=open(B+f).read(); assert s.count(a)==1,(f,s.count(a)); open(B+f,'w').write(s.replace(a,b))
ed('itkAnchorOpenCloseLine.hxx','  if (bufflength <= m_Size / 2)\n','''  if (m_Size <= 1)
  {
    return;
  }
  if (bufflength <= m_Size / 2 + %s)
'''%sys.argv[1])
ed('itkAnchorErodeDilateLine.hxx','  if (bufflength <= m_Size / 2)\n','''  if (m_Size <= 1)
  {
    std::copy_n(inbuffer.begin(), bufflength, buffer.begin());
    return;
  }
  if (bufflength <= m_Size / 2)
''')
ed('itkAnchorErodeDilateLine.hxx','if (StrictCompare(Extreme, inbuffer[i]))','if (StrictCompare(inbuffer[i], Extreme))')
