/-
  LeechT8CertCanary.lean
  ======================
  Pure-kernel Lean 4.36 exterior canary closing ALL 3 Dawson-Sankoff polytope boxes
  (`dsBox0` 4/8 + `dsBox1` 2/8 + `dsBox2` 2/8 = 8/8 vertices) on the tightest-margin
  Leech `T₈` exterior orbit `oid = 1329` (`kn2 = 496`, `|Stab| = 40,320`):
    - `dsBox0 = ⟨22874, 2747, 24083284⟩`: `s=819, g=51, al=13, bR=6`, min margin `50801183591552` (`+92.406815`, ratio `1.6739`),
    - `dsBox1 = ⟨22920, 2909, 0⟩`: `s=1000, g=35, al=20, bR=6`, min margin `272627624057920` (`+495.906759`, ratio `4.6977`),
    - `dsBox2 = ⟨25331, 3114, 0⟩`: `s=1200, g=51, al=20, bR=6`, min margin `381615954072064` (`+694.155377`, ratio `5.5807`).

  Modularized across `LeechT8CertCanaryBase` + `LeechT8CertCanaryBox{0,1,2}` so every
  individual module and `nanoda_bin` leaf stays <= 2.7 GiB RSS (<= 4.0 GiB cap, 0 swaps).
  ZERO `native_decide`, ZERO Mathlib!
-/
import LeechT8CertCanaryBox0
import LeechT8CertCanaryBox1
import LeechT8CertCanaryBox2

namespace LeechT8

/-- Complete all-3-box (`8/8` Dawson-Sankoff polytope vertices) pure-kernel closure on
    tightest exterior orbit `oid = 1329`: all 3 certificates share identical `k0_1329` and
    `base_1329`, cover `dsBox0`, `dsBox1`, and `dsBox2`, and pass `checkLeechOrbitNat`. -/
theorem orbitCert1329_all3boxes_valid :
    orbitCert1329Box0.k0Num = k0_1329 ∧
    orbitCert1329Box1.k0Num = k0_1329 ∧
    orbitCert1329Box2.k0Num = k0_1329 ∧
    orbitCert1329Box0.base = base_1329 ∧
    orbitCert1329Box1.base = base_1329 ∧
    orbitCert1329Box2.base = base_1329 ∧
    orbitCert1329Box0.box = dsBox0 ∧
    orbitCert1329Box1.box = dsBox1 ∧
    orbitCert1329Box2.box = dsBox2 ∧
    checkLeechOrbitNat orbitCert1329Box0 = true ∧
    checkLeechOrbitNat orbitCert1329Box1 = true ∧
    checkLeechOrbitNat orbitCert1329Box2 = true :=
  ⟨rfl, rfl, rfl, rfl, rfl, rfl, rfl, rfl, rfl,
   orbitCert1329Box0_valid, orbitCert1329Box1_valid, orbitCert1329Box2_valid⟩

end LeechT8
