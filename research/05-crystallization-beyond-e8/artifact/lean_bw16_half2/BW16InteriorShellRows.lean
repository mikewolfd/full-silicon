import BW16Half2CertKernel
namespace BW16Half2

/-- The angular moment of one anchor against a half-shell. -/
def anchorMoment (s : List Vec16I) (d : Nat) (v : Vec16I) : Int :=
  (s.map (fun w => (dot16 v w)^(2*d))).sum

def shellPair (i j : Nat) (r : Int) : Vec16I := vec16OfEntries [(i,2),(j,r)]
def shell8Row (s : List Nat) (b : Nat) : Vec16I := vec16OfEntries (mkSignsR8 b 0 1 [] s)
def shell12Row (s : List Nat) (p b : Nat) : Vec16I :=
  vec16OfEntries ((p,2) :: mkSignsR12 b 0 1 [] s)

def baseSupport : List Nat := [8,9,10,11,12,13,14,15]
def outerCoords (s : List Nat) := (List.range 16).filter (fun p => !s.contains p)

end BW16Half2
