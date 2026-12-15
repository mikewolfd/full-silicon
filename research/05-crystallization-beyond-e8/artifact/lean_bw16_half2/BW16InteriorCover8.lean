import BW16InteriorCoverDefs

namespace BW16Half2

set_option maxRecDepth 16384
set_option maxHeartbeats 4000000

theorem signsCover8 : Hall (List.range 64) (fun b =>
    ∃ ms, shell8Row baseSupport b = movedAnchor ms (shell8Row baseSupport 0)) := by
  change Hall [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23, 24, 25, 26, 27, 28, 29, 30, 31, 32, 33, 34, 35, 36, 37, 38, 39, 40, 41, 42, 43, 44, 45, 46, 47, 48, 49, 50, 51, 52, 53, 54, 55, 56, 57, 58, 59, 60, 61, 62, 63] _
  refine consH ?_ (consH ?_ (consH ?_ (consH ?_ (consH ?_ (consH ?_ (consH ?_ (consH ?_ (consH ?_ (consH ?_ (consH ?_ (consH ?_ (consH ?_ (consH ?_ (consH ?_ (consH ?_ (consH ?_ (consH ?_ (consH ?_ (consH ?_ (consH ?_ (consH ?_ (consH ?_ (consH ?_ (consH ?_ (consH ?_ (consH ?_ (consH ?_ (consH ?_ (consH ?_ (consH ?_ (consH ?_ (consH ?_ (consH ?_ (consH ?_ (consH ?_ (consH ?_ (consH ?_ (consH ?_ (consH ?_ (consH ?_ (consH ?_ (consH ?_ (consH ?_ (consH ?_ (consH ?_ (consH ?_ (consH ?_ (consH ?_ (consH ?_ (consH ?_ (consH ?_ (consH ?_ (consH ?_ (consH ?_ (consH ?_ (consH ?_ (consH ?_ (consH ?_ (consH ?_ (consH ?_ (consH ?_ (consH ?_ (consH ?_ (nilH))))))))))))))))))))))))))))))))))))))))))))))))))))))))))))))))
  · exact ⟨[], rfl⟩
  · exact ⟨[.sg0, .sg01, .sg02], rfl⟩
  · exact ⟨[.sg1, .sg01, .sg12], rfl⟩
  · exact ⟨[.sg0, .sg1, .sg02, .sg12], rfl⟩
  · exact ⟨[.sg01], rfl⟩
  · exact ⟨[.sg0, .sg02], rfl⟩
  · exact ⟨[.sg1, .sg12], rfl⟩
  · exact ⟨[.sg0, .sg1, .sg01, .sg02, .sg12], rfl⟩
  · exact ⟨[.sg2, .sg02, .sg12], rfl⟩
  · exact ⟨[.sg0, .sg2, .sg01, .sg12], rfl⟩
  · exact ⟨[.sg1, .sg2, .sg01, .sg02], rfl⟩
  · exact ⟨[.sg0, .sg1, .sg2], rfl⟩
  · exact ⟨[.sg2, .sg01, .sg02, .sg12], rfl⟩
  · exact ⟨[.sg0, .sg2, .sg12], rfl⟩
  · exact ⟨[.sg1, .sg2, .sg02], rfl⟩
  · exact ⟨[.sg0, .sg1, .sg2, .sg01], rfl⟩
  · exact ⟨[.sg02], rfl⟩
  · exact ⟨[.sg0, .sg01], rfl⟩
  · exact ⟨[.sg1, .sg01, .sg02, .sg12], rfl⟩
  · exact ⟨[.sg0, .sg1, .sg12], rfl⟩
  · exact ⟨[.sg01, .sg02], rfl⟩
  · exact ⟨[.sg0], rfl⟩
  · exact ⟨[.sg1, .sg02, .sg12], rfl⟩
  · exact ⟨[.sg0, .sg1, .sg01, .sg12], rfl⟩
  · exact ⟨[.sg2, .sg12], rfl⟩
  · exact ⟨[.sg0, .sg2, .sg01, .sg02, .sg12], rfl⟩
  · exact ⟨[.sg1, .sg2, .sg01], rfl⟩
  · exact ⟨[.sg0, .sg1, .sg2, .sg02], rfl⟩
  · exact ⟨[.sg2, .sg01, .sg12], rfl⟩
  · exact ⟨[.sg0, .sg2, .sg02, .sg12], rfl⟩
  · exact ⟨[.sg1, .sg2], rfl⟩
  · exact ⟨[.sg0, .sg1, .sg2, .sg01, .sg02], rfl⟩
  · exact ⟨[.sg12], rfl⟩
  · exact ⟨[.sg0, .sg01, .sg02, .sg12], rfl⟩
  · exact ⟨[.sg1, .sg01], rfl⟩
  · exact ⟨[.sg0, .sg1, .sg02], rfl⟩
  · exact ⟨[.sg01, .sg12], rfl⟩
  · exact ⟨[.sg0, .sg02, .sg12], rfl⟩
  · exact ⟨[.sg1], rfl⟩
  · exact ⟨[.sg0, .sg1, .sg01, .sg02], rfl⟩
  · exact ⟨[.sg2, .sg02], rfl⟩
  · exact ⟨[.sg0, .sg2, .sg01], rfl⟩
  · exact ⟨[.sg1, .sg2, .sg01, .sg02, .sg12], rfl⟩
  · exact ⟨[.sg0, .sg1, .sg2, .sg12], rfl⟩
  · exact ⟨[.sg2, .sg01, .sg02], rfl⟩
  · exact ⟨[.sg0, .sg2], rfl⟩
  · exact ⟨[.sg1, .sg2, .sg02, .sg12], rfl⟩
  · exact ⟨[.sg0, .sg1, .sg2, .sg01, .sg12], rfl⟩
  · exact ⟨[.sg02, .sg12], rfl⟩
  · exact ⟨[.sg0, .sg01, .sg12], rfl⟩
  · exact ⟨[.sg1, .sg01, .sg02], rfl⟩
  · exact ⟨[.sg0, .sg1], rfl⟩
  · exact ⟨[.sg01, .sg02, .sg12], rfl⟩
  · exact ⟨[.sg0, .sg12], rfl⟩
  · exact ⟨[.sg1, .sg02], rfl⟩
  · exact ⟨[.sg0, .sg1, .sg01], rfl⟩
  · exact ⟨[.sg2], rfl⟩
  · exact ⟨[.sg0, .sg2, .sg01, .sg02], rfl⟩
  · exact ⟨[.sg1, .sg2, .sg01, .sg12], rfl⟩
  · exact ⟨[.sg0, .sg1, .sg2, .sg02, .sg12], rfl⟩
  · exact ⟨[.sg2, .sg01], rfl⟩
  · exact ⟨[.sg0, .sg2, .sg02], rfl⟩
  · exact ⟨[.sg1, .sg2, .sg12], rfl⟩
  · exact ⟨[.sg0, .sg1, .sg2, .sg01, .sg02, .sg12], rfl⟩

theorem supportCover8 : Hall rm14Weight8Supports (fun s => 
    ∃ ms, ∀ b, shell8Row s b = movedAnchor ms (shell8Row baseSupport b)) := by
  change Hall [[8, 9, 10, 11, 12, 13, 14, 15], [4, 5, 6, 7, 12, 13, 14, 15], [4, 5, 6, 7, 8, 9, 10, 11], [2, 3, 6, 7, 10, 11, 14, 15], [2, 3, 6, 7, 8, 9, 12, 13], [2, 3, 4, 5, 10, 11, 12, 13], [2, 3, 4, 5, 8, 9, 14, 15], [1, 3, 5, 7, 9, 11, 13, 15], [1, 3, 5, 7, 8, 10, 12, 14], [1, 3, 4, 6, 9, 11, 12, 14], [1, 3, 4, 6, 8, 10, 13, 15], [1, 2, 5, 6, 9, 10, 13, 14], [1, 2, 5, 6, 8, 11, 12, 15], [1, 2, 4, 7, 9, 10, 12, 15], [1, 2, 4, 7, 8, 11, 13, 14], [0, 1, 2, 3, 4, 5, 6, 7], [0, 1, 2, 3, 8, 9, 10, 11], [0, 1, 2, 3, 12, 13, 14, 15], [0, 1, 4, 5, 8, 9, 12, 13], [0, 1, 4, 5, 10, 11, 14, 15], [0, 1, 6, 7, 8, 9, 14, 15], [0, 1, 6, 7, 10, 11, 12, 13], [0, 2, 4, 6, 8, 10, 12, 14], [0, 2, 4, 6, 9, 11, 13, 15], [0, 2, 5, 7, 8, 10, 13, 15], [0, 2, 5, 7, 9, 11, 12, 14], [0, 3, 4, 7, 8, 11, 12, 15], [0, 3, 4, 7, 9, 10, 13, 14], [0, 3, 5, 6, 8, 11, 13, 14], [0, 3, 5, 6, 9, 10, 12, 15]] _
  refine consH ?_ (consH ?_ (consH ?_ (consH ?_ (consH ?_ (consH ?_ (consH ?_ (consH ?_ (consH ?_ (consH ?_ (consH ?_ (consH ?_ (consH ?_ (consH ?_ (consH ?_ (consH ?_ (consH ?_ (consH ?_ (consH ?_ (consH ?_ (consH ?_ (consH ?_ (consH ?_ (consH ?_ (consH ?_ (consH ?_ (consH ?_ (consH ?_ (consH ?_ (consH ?_ (nilH))))))))))))))))))))))))))))))
  · exact ⟨[], fun b => rfl⟩
  · exact ⟨[.cx23, .cx32, .cx23], fun b => rfl⟩
  · exact ⟨[.cx32, .cx23], fun b => rfl⟩
  · exact ⟨[.cx12, .cx21, .cx23, .cx32, .cx13, .cx23], fun b => rfl⟩
  · exact ⟨[.cx12, .cx21, .cx12, .cx32, .cx23], fun b => rfl⟩
  · exact ⟨[.cx21, .cx23, .cx32, .cx13, .cx23], fun b => rfl⟩
  · exact ⟨[.cx21, .cx12, .cx32, .cx23], fun b => rfl⟩
  · exact ⟨[.cx01, .cx10, .cx12, .cx21, .cx23, .cx32, .cx03, .cx13, .cx23], fun b => rfl⟩
  · exact ⟨[.cx01, .cx10, .cx12, .cx21, .cx02, .cx12, .cx32, .cx23], fun b => rfl⟩
  · exact ⟨[.cx01, .cx10, .cx01, .cx21, .cx23, .cx32, .cx13, .cx23], fun b => rfl⟩
  · exact ⟨[.cx01, .cx10, .cx01, .cx21, .cx12, .cx32, .cx23], fun b => rfl⟩
  · exact ⟨[.cx10, .cx12, .cx21, .cx23, .cx32, .cx03, .cx13, .cx23], fun b => rfl⟩
  · exact ⟨[.cx10, .cx12, .cx21, .cx02, .cx12, .cx32, .cx23], fun b => rfl⟩
  · exact ⟨[.cx10, .cx01, .cx21, .cx23, .cx32, .cx13, .cx23], fun b => rfl⟩
  · exact ⟨[.cx10, .cx01, .cx21, .cx12, .cx32, .cx23], fun b => rfl⟩
  · exact ⟨[.tr3], fun b => rfl⟩
  · exact ⟨[.tr2, .cx23, .cx32, .cx23], fun b => rfl⟩
  · exact ⟨[.tr2, .cx32, .cx23], fun b => rfl⟩
  · exact ⟨[.tr1, .cx12, .cx21, .cx23, .cx32, .cx13, .cx23], fun b => rfl⟩
  · exact ⟨[.tr1, .cx12, .cx21, .cx12, .cx32, .cx23], fun b => rfl⟩
  · exact ⟨[.tr1, .cx21, .cx23, .cx32, .cx13, .cx23], fun b => rfl⟩
  · exact ⟨[.tr1, .cx21, .cx12, .cx32, .cx23], fun b => rfl⟩
  · exact ⟨[.tr0, .cx01, .cx10, .cx12, .cx21, .cx23, .cx32, .cx03, .cx13, .cx23], fun b => rfl⟩
  · exact ⟨[.tr0, .cx01, .cx10, .cx12, .cx21, .cx02, .cx12, .cx32, .cx23], fun b => rfl⟩
  · exact ⟨[.tr0, .cx01, .cx10, .cx01, .cx21, .cx23, .cx32, .cx13, .cx23], fun b => rfl⟩
  · exact ⟨[.tr0, .cx01, .cx10, .cx01, .cx21, .cx12, .cx32, .cx23], fun b => rfl⟩
  · exact ⟨[.tr0, .cx10, .cx12, .cx21, .cx23, .cx32, .cx03, .cx13, .cx23], fun b => rfl⟩
  · exact ⟨[.tr0, .cx10, .cx12, .cx21, .cx02, .cx12, .cx32, .cx23], fun b => rfl⟩
  · exact ⟨[.tr0, .cx10, .cx01, .cx21, .cx23, .cx32, .cx13, .cx23], fun b => rfl⟩
  · exact ⟨[.tr0, .cx10, .cx01, .cx21, .cx12, .cx32, .cx23], fun b => rfl⟩

theorem pairCover : Hall (List.range 16) (fun i => Hall ((List.range 16).filter (fun j => i < j)) (fun j =>
    ∃ ms, ∀ r, shellPair i j r = movedAnchor ms (shellPair 0 1 r))) := by
  change Hall [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15] _
  refine consH ?_ (consH ?_ (consH ?_ (consH ?_ (consH ?_ (consH ?_ (consH ?_ (consH ?_ (consH ?_ (consH ?_ (consH ?_ (consH ?_ (consH ?_ (consH ?_ (consH ?_ (consH ?_ (nilH))))))))))))))))
  · change Hall [1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15] _
    refine consH ?_ (consH ?_ (consH ?_ (consH ?_ (consH ?_ (consH ?_ (consH ?_ (consH ?_ (consH ?_ (consH ?_ (consH ?_ (consH ?_ (consH ?_ (consH ?_ (consH ?_ (nilH)))))))))))))))
    · exact ⟨[], fun r => rfl⟩
    · exact ⟨[.cx01, .cx10, .cx01], fun r => rfl⟩
    · exact ⟨[.cx10, .cx01], fun r => rfl⟩
    · exact ⟨[.cx02, .cx20, .cx12, .cx01, .cx21, .cx02, .cx12], fun r => rfl⟩
    · exact ⟨[.cx20, .cx12, .cx01, .cx21, .cx02, .cx12], fun r => rfl⟩
    · exact ⟨[.cx01, .cx10, .cx20, .cx01, .cx21, .cx02], fun r => rfl⟩
    · exact ⟨[.cx10, .cx20, .cx01, .cx21, .cx02, .cx12], fun r => rfl⟩
    · exact ⟨[.cx03, .cx30, .cx13, .cx01, .cx31, .cx23, .cx02, .cx12, .cx32, .cx03, .cx13, .cx23], fun r => rfl⟩
    · exact ⟨[.cx30, .cx13, .cx01, .cx31, .cx23, .cx02, .cx12, .cx32, .cx03, .cx13, .cx23], fun r => rfl⟩
    · exact ⟨[.cx01, .cx10, .cx30, .cx01, .cx31, .cx23, .cx02, .cx32, .cx03, .cx23], fun r => rfl⟩
    · exact ⟨[.cx10, .cx30, .cx01, .cx31, .cx23, .cx02, .cx12, .cx32, .cx03, .cx13, .cx23], fun r => rfl⟩
    · exact ⟨[.cx02, .cx20, .cx30, .cx12, .cx01, .cx21, .cx31, .cx02, .cx12, .cx32, .cx03], fun r => rfl⟩
    · exact ⟨[.cx20, .cx30, .cx12, .cx01, .cx21, .cx31, .cx02, .cx12, .cx32, .cx03, .cx13], fun r => rfl⟩
    · exact ⟨[.cx01, .cx10, .cx20, .cx30, .cx01, .cx21, .cx31, .cx02, .cx32, .cx03, .cx23], fun r => rfl⟩
    · exact ⟨[.cx10, .cx20, .cx30, .cx01, .cx21, .cx31, .cx02, .cx12, .cx32, .cx03, .cx13, .cx23], fun r => rfl⟩
  · change Hall [2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15] _
    refine consH ?_ (consH ?_ (consH ?_ (consH ?_ (consH ?_ (consH ?_ (consH ?_ (consH ?_ (consH ?_ (consH ?_ (consH ?_ (consH ?_ (consH ?_ (consH ?_ (nilH))))))))))))))
    · exact ⟨[.tr0, .cx10, .cx01], fun r => rfl⟩
    · exact ⟨[.tr0, .cx01, .cx10, .cx01], fun r => rfl⟩
    · exact ⟨[.tr0, .cx20, .cx12, .cx01, .cx21, .cx02, .cx12], fun r => rfl⟩
    · exact ⟨[.tr0, .cx02, .cx20, .cx12, .cx01, .cx21, .cx02, .cx12], fun r => rfl⟩
    · exact ⟨[.tr0, .cx10, .cx20, .cx01, .cx21, .cx02, .cx12], fun r => rfl⟩
    · exact ⟨[.tr0, .cx01, .cx10, .cx20, .cx01, .cx21, .cx02], fun r => rfl⟩
    · exact ⟨[.tr0, .cx30, .cx13, .cx01, .cx31, .cx23, .cx02, .cx12, .cx32, .cx03, .cx13, .cx23], fun r => rfl⟩
    · exact ⟨[.tr0, .cx03, .cx30, .cx13, .cx01, .cx31, .cx23, .cx02, .cx12, .cx32, .cx03, .cx13, .cx23], fun r => rfl⟩
    · exact ⟨[.tr0, .cx10, .cx30, .cx01, .cx31, .cx23, .cx02, .cx12, .cx32, .cx03, .cx13, .cx23], fun r => rfl⟩
    · exact ⟨[.tr0, .cx01, .cx10, .cx30, .cx01, .cx31, .cx23, .cx02, .cx32, .cx03, .cx23], fun r => rfl⟩
    · exact ⟨[.tr0, .cx20, .cx30, .cx12, .cx01, .cx21, .cx31, .cx02, .cx12, .cx32, .cx03, .cx13], fun r => rfl⟩
    · exact ⟨[.tr0, .cx02, .cx20, .cx30, .cx12, .cx01, .cx21, .cx31, .cx02, .cx12, .cx32, .cx03], fun r => rfl⟩
    · exact ⟨[.tr0, .cx10, .cx20, .cx30, .cx01, .cx21, .cx31, .cx02, .cx12, .cx32, .cx03, .cx13, .cx23], fun r => rfl⟩
    · exact ⟨[.tr0, .cx01, .cx10, .cx20, .cx30, .cx01, .cx21, .cx31, .cx02, .cx32, .cx03, .cx23], fun r => rfl⟩
  · change Hall [3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15] _
    refine consH ?_ (consH ?_ (consH ?_ (consH ?_ (consH ?_ (consH ?_ (consH ?_ (consH ?_ (consH ?_ (consH ?_ (consH ?_ (consH ?_ (consH ?_ (nilH)))))))))))))
    · exact ⟨[.tr1], fun r => rfl⟩
    · exact ⟨[.tr1, .cx01, .cx10, .cx20, .cx01, .cx21, .cx02], fun r => rfl⟩
    · exact ⟨[.tr1, .cx10, .cx20, .cx01, .cx21, .cx02, .cx12], fun r => rfl⟩
    · exact ⟨[.tr1, .cx02, .cx20, .cx12, .cx01, .cx21, .cx02, .cx12], fun r => rfl⟩
    · exact ⟨[.tr1, .cx20, .cx12, .cx01, .cx21, .cx02, .cx12], fun r => rfl⟩
    · exact ⟨[.tr1, .cx01, .cx10, .cx30, .cx01, .cx31, .cx23, .cx02, .cx32, .cx03, .cx23], fun r => rfl⟩
    · exact ⟨[.tr1, .cx10, .cx30, .cx01, .cx31, .cx23, .cx02, .cx12, .cx32, .cx03, .cx13, .cx23], fun r => rfl⟩
    · exact ⟨[.tr1, .cx03, .cx30, .cx13, .cx01, .cx31, .cx23, .cx02, .cx12, .cx32, .cx03, .cx13, .cx23], fun r => rfl⟩
    · exact ⟨[.tr1, .cx30, .cx13, .cx01, .cx31, .cx23, .cx02, .cx12, .cx32, .cx03, .cx13, .cx23], fun r => rfl⟩
    · exact ⟨[.tr1, .cx01, .cx10, .cx20, .cx30, .cx01, .cx21, .cx31, .cx02, .cx32, .cx03, .cx23], fun r => rfl⟩
    · exact ⟨[.tr1, .cx10, .cx20, .cx30, .cx01, .cx21, .cx31, .cx02, .cx12, .cx32, .cx03, .cx13, .cx23], fun r => rfl⟩
    · exact ⟨[.tr1, .cx02, .cx20, .cx30, .cx12, .cx01, .cx21, .cx31, .cx02, .cx12, .cx32, .cx03], fun r => rfl⟩
    · exact ⟨[.tr1, .cx20, .cx30, .cx12, .cx01, .cx21, .cx31, .cx02, .cx12, .cx32, .cx03, .cx13], fun r => rfl⟩
  · change Hall [4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15] _
    refine consH ?_ (consH ?_ (consH ?_ (consH ?_ (consH ?_ (consH ?_ (consH ?_ (consH ?_ (consH ?_ (consH ?_ (consH ?_ (consH ?_ (nilH))))))))))))
    · exact ⟨[.tr0, .tr1, .cx10, .cx20, .cx01, .cx21, .cx02, .cx12], fun r => rfl⟩
    · exact ⟨[.tr0, .tr1, .cx01, .cx10, .cx20, .cx01, .cx21, .cx02], fun r => rfl⟩
    · exact ⟨[.tr0, .tr1, .cx20, .cx12, .cx01, .cx21, .cx02, .cx12], fun r => rfl⟩
    · exact ⟨[.tr0, .tr1, .cx02, .cx20, .cx12, .cx01, .cx21, .cx02, .cx12], fun r => rfl⟩
    · exact ⟨[.tr0, .tr1, .cx10, .cx30, .cx01, .cx31, .cx23, .cx02, .cx12, .cx32, .cx03, .cx13, .cx23], fun r => rfl⟩
    · exact ⟨[.tr0, .tr1, .cx01, .cx10, .cx30, .cx01, .cx31, .cx23, .cx02, .cx32, .cx03, .cx23], fun r => rfl⟩
    · exact ⟨[.tr0, .tr1, .cx30, .cx13, .cx01, .cx31, .cx23, .cx02, .cx12, .cx32, .cx03, .cx13, .cx23], fun r => rfl⟩
    · exact ⟨[.tr0, .tr1, .cx03, .cx30, .cx13, .cx01, .cx31, .cx23, .cx02, .cx12, .cx32, .cx03, .cx13, .cx23], fun r => rfl⟩
    · exact ⟨[.tr0, .tr1, .cx10, .cx20, .cx30, .cx01, .cx21, .cx31, .cx02, .cx12, .cx32, .cx03, .cx13, .cx23], fun r => rfl⟩
    · exact ⟨[.tr0, .tr1, .cx01, .cx10, .cx20, .cx30, .cx01, .cx21, .cx31, .cx02, .cx32, .cx03, .cx23], fun r => rfl⟩
    · exact ⟨[.tr0, .tr1, .cx20, .cx30, .cx12, .cx01, .cx21, .cx31, .cx02, .cx12, .cx32, .cx03, .cx13], fun r => rfl⟩
    · exact ⟨[.tr0, .tr1, .cx02, .cx20, .cx30, .cx12, .cx01, .cx21, .cx31, .cx02, .cx12, .cx32, .cx03], fun r => rfl⟩
  · change Hall [5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15] _
    refine consH ?_ (consH ?_ (consH ?_ (consH ?_ (consH ?_ (consH ?_ (consH ?_ (consH ?_ (consH ?_ (consH ?_ (consH ?_ (nilH)))))))))))
    · exact ⟨[.tr2], fun r => rfl⟩
    · exact ⟨[.tr2, .cx01, .cx10, .cx01], fun r => rfl⟩
    · exact ⟨[.tr2, .cx10, .cx01], fun r => rfl⟩
    · exact ⟨[.tr2, .cx02, .cx20, .cx30, .cx12, .cx01, .cx21, .cx31, .cx02, .cx12, .cx32, .cx03], fun r => rfl⟩
    · exact ⟨[.tr2, .cx20, .cx30, .cx12, .cx01, .cx21, .cx31, .cx02, .cx12, .cx32, .cx03, .cx13], fun r => rfl⟩
    · exact ⟨[.tr2, .cx01, .cx10, .cx20, .cx30, .cx01, .cx21, .cx31, .cx02, .cx32, .cx03, .cx23], fun r => rfl⟩
    · exact ⟨[.tr2, .cx10, .cx20, .cx30, .cx01, .cx21, .cx31, .cx02, .cx12, .cx32, .cx03, .cx13, .cx23], fun r => rfl⟩
    · exact ⟨[.tr2, .cx03, .cx30, .cx13, .cx01, .cx31, .cx23, .cx02, .cx12, .cx32, .cx03, .cx13, .cx23], fun r => rfl⟩
    · exact ⟨[.tr2, .cx30, .cx13, .cx01, .cx31, .cx23, .cx02, .cx12, .cx32, .cx03, .cx13, .cx23], fun r => rfl⟩
    · exact ⟨[.tr2, .cx01, .cx10, .cx30, .cx01, .cx31, .cx23, .cx02, .cx32, .cx03, .cx23], fun r => rfl⟩
    · exact ⟨[.tr2, .cx10, .cx30, .cx01, .cx31, .cx23, .cx02, .cx12, .cx32, .cx03, .cx13, .cx23], fun r => rfl⟩
  · change Hall [6, 7, 8, 9, 10, 11, 12, 13, 14, 15] _
    refine consH ?_ (consH ?_ (consH ?_ (consH ?_ (consH ?_ (consH ?_ (consH ?_ (consH ?_ (consH ?_ (consH ?_ (nilH))))))))))
    · exact ⟨[.tr0, .tr2, .cx10, .cx01], fun r => rfl⟩
    · exact ⟨[.tr0, .tr2, .cx01, .cx10, .cx01], fun r => rfl⟩
    · exact ⟨[.tr0, .tr2, .cx20, .cx30, .cx12, .cx01, .cx21, .cx31, .cx02, .cx12, .cx32, .cx03, .cx13], fun r => rfl⟩
    · exact ⟨[.tr0, .tr2, .cx02, .cx20, .cx30, .cx12, .cx01, .cx21, .cx31, .cx02, .cx12, .cx32, .cx03], fun r => rfl⟩
    · exact ⟨[.tr0, .tr2, .cx10, .cx20, .cx30, .cx01, .cx21, .cx31, .cx02, .cx12, .cx32, .cx03, .cx13, .cx23], fun r => rfl⟩
    · exact ⟨[.tr0, .tr2, .cx01, .cx10, .cx20, .cx30, .cx01, .cx21, .cx31, .cx02, .cx32, .cx03, .cx23], fun r => rfl⟩
    · exact ⟨[.tr0, .tr2, .cx30, .cx13, .cx01, .cx31, .cx23, .cx02, .cx12, .cx32, .cx03, .cx13, .cx23], fun r => rfl⟩
    · exact ⟨[.tr0, .tr2, .cx03, .cx30, .cx13, .cx01, .cx31, .cx23, .cx02, .cx12, .cx32, .cx03, .cx13, .cx23], fun r => rfl⟩
    · exact ⟨[.tr0, .tr2, .cx10, .cx30, .cx01, .cx31, .cx23, .cx02, .cx12, .cx32, .cx03, .cx13, .cx23], fun r => rfl⟩
    · exact ⟨[.tr0, .tr2, .cx01, .cx10, .cx30, .cx01, .cx31, .cx23, .cx02, .cx32, .cx03, .cx23], fun r => rfl⟩
  · change Hall [7, 8, 9, 10, 11, 12, 13, 14, 15] _
    refine consH ?_ (consH ?_ (consH ?_ (consH ?_ (consH ?_ (consH ?_ (consH ?_ (consH ?_ (consH ?_ (nilH)))))))))
    · exact ⟨[.tr1, .tr2], fun r => rfl⟩
    · exact ⟨[.tr1, .tr2, .cx01, .cx10, .cx20, .cx30, .cx01, .cx21, .cx31, .cx02, .cx32, .cx03, .cx23], fun r => rfl⟩
    · exact ⟨[.tr1, .tr2, .cx10, .cx20, .cx30, .cx01, .cx21, .cx31, .cx02, .cx12, .cx32, .cx03, .cx13, .cx23], fun r => rfl⟩
    · exact ⟨[.tr1, .tr2, .cx02, .cx20, .cx30, .cx12, .cx01, .cx21, .cx31, .cx02, .cx12, .cx32, .cx03], fun r => rfl⟩
    · exact ⟨[.tr1, .tr2, .cx20, .cx30, .cx12, .cx01, .cx21, .cx31, .cx02, .cx12, .cx32, .cx03, .cx13], fun r => rfl⟩
    · exact ⟨[.tr1, .tr2, .cx01, .cx10, .cx30, .cx01, .cx31, .cx23, .cx02, .cx32, .cx03, .cx23], fun r => rfl⟩
    · exact ⟨[.tr1, .tr2, .cx10, .cx30, .cx01, .cx31, .cx23, .cx02, .cx12, .cx32, .cx03, .cx13, .cx23], fun r => rfl⟩
    · exact ⟨[.tr1, .tr2, .cx03, .cx30, .cx13, .cx01, .cx31, .cx23, .cx02, .cx12, .cx32, .cx03, .cx13, .cx23], fun r => rfl⟩
    · exact ⟨[.tr1, .tr2, .cx30, .cx13, .cx01, .cx31, .cx23, .cx02, .cx12, .cx32, .cx03, .cx13, .cx23], fun r => rfl⟩
  · change Hall [8, 9, 10, 11, 12, 13, 14, 15] _
    refine consH ?_ (consH ?_ (consH ?_ (consH ?_ (consH ?_ (consH ?_ (consH ?_ (consH ?_ (nilH))))))))
    · exact ⟨[.tr0, .tr1, .tr2, .cx10, .cx20, .cx30, .cx01, .cx21, .cx31, .cx02, .cx12, .cx32, .cx03, .cx13, .cx23], fun r => rfl⟩
    · exact ⟨[.tr0, .tr1, .tr2, .cx01, .cx10, .cx20, .cx30, .cx01, .cx21, .cx31, .cx02, .cx32, .cx03, .cx23], fun r => rfl⟩
    · exact ⟨[.tr0, .tr1, .tr2, .cx20, .cx30, .cx12, .cx01, .cx21, .cx31, .cx02, .cx12, .cx32, .cx03, .cx13], fun r => rfl⟩
    · exact ⟨[.tr0, .tr1, .tr2, .cx02, .cx20, .cx30, .cx12, .cx01, .cx21, .cx31, .cx02, .cx12, .cx32, .cx03], fun r => rfl⟩
    · exact ⟨[.tr0, .tr1, .tr2, .cx10, .cx30, .cx01, .cx31, .cx23, .cx02, .cx12, .cx32, .cx03, .cx13, .cx23], fun r => rfl⟩
    · exact ⟨[.tr0, .tr1, .tr2, .cx01, .cx10, .cx30, .cx01, .cx31, .cx23, .cx02, .cx32, .cx03, .cx23], fun r => rfl⟩
    · exact ⟨[.tr0, .tr1, .tr2, .cx30, .cx13, .cx01, .cx31, .cx23, .cx02, .cx12, .cx32, .cx03, .cx13, .cx23], fun r => rfl⟩
    · exact ⟨[.tr0, .tr1, .tr2, .cx03, .cx30, .cx13, .cx01, .cx31, .cx23, .cx02, .cx12, .cx32, .cx03, .cx13, .cx23], fun r => rfl⟩
  · change Hall [9, 10, 11, 12, 13, 14, 15] _
    refine consH ?_ (consH ?_ (consH ?_ (consH ?_ (consH ?_ (consH ?_ (consH ?_ (nilH)))))))
    · exact ⟨[.tr3], fun r => rfl⟩
    · exact ⟨[.tr3, .cx01, .cx10, .cx01], fun r => rfl⟩
    · exact ⟨[.tr3, .cx10, .cx01], fun r => rfl⟩
    · exact ⟨[.tr3, .cx02, .cx20, .cx12, .cx01, .cx21, .cx02, .cx12], fun r => rfl⟩
    · exact ⟨[.tr3, .cx20, .cx12, .cx01, .cx21, .cx02, .cx12], fun r => rfl⟩
    · exact ⟨[.tr3, .cx01, .cx10, .cx20, .cx01, .cx21, .cx02], fun r => rfl⟩
    · exact ⟨[.tr3, .cx10, .cx20, .cx01, .cx21, .cx02, .cx12], fun r => rfl⟩
  · change Hall [10, 11, 12, 13, 14, 15] _
    refine consH ?_ (consH ?_ (consH ?_ (consH ?_ (consH ?_ (consH ?_ (nilH))))))
    · exact ⟨[.tr0, .tr3, .cx10, .cx01], fun r => rfl⟩
    · exact ⟨[.tr0, .tr3, .cx01, .cx10, .cx01], fun r => rfl⟩
    · exact ⟨[.tr0, .tr3, .cx20, .cx12, .cx01, .cx21, .cx02, .cx12], fun r => rfl⟩
    · exact ⟨[.tr0, .tr3, .cx02, .cx20, .cx12, .cx01, .cx21, .cx02, .cx12], fun r => rfl⟩
    · exact ⟨[.tr0, .tr3, .cx10, .cx20, .cx01, .cx21, .cx02, .cx12], fun r => rfl⟩
    · exact ⟨[.tr0, .tr3, .cx01, .cx10, .cx20, .cx01, .cx21, .cx02], fun r => rfl⟩
  · change Hall [11, 12, 13, 14, 15] _
    refine consH ?_ (consH ?_ (consH ?_ (consH ?_ (consH ?_ (nilH)))))
    · exact ⟨[.tr1, .tr3], fun r => rfl⟩
    · exact ⟨[.tr1, .tr3, .cx01, .cx10, .cx20, .cx01, .cx21, .cx02], fun r => rfl⟩
    · exact ⟨[.tr1, .tr3, .cx10, .cx20, .cx01, .cx21, .cx02, .cx12], fun r => rfl⟩
    · exact ⟨[.tr1, .tr3, .cx02, .cx20, .cx12, .cx01, .cx21, .cx02, .cx12], fun r => rfl⟩
    · exact ⟨[.tr1, .tr3, .cx20, .cx12, .cx01, .cx21, .cx02, .cx12], fun r => rfl⟩
  · change Hall [12, 13, 14, 15] _
    refine consH ?_ (consH ?_ (consH ?_ (consH ?_ (nilH))))
    · exact ⟨[.tr0, .tr1, .tr3, .cx10, .cx20, .cx01, .cx21, .cx02, .cx12], fun r => rfl⟩
    · exact ⟨[.tr0, .tr1, .tr3, .cx01, .cx10, .cx20, .cx01, .cx21, .cx02], fun r => rfl⟩
    · exact ⟨[.tr0, .tr1, .tr3, .cx20, .cx12, .cx01, .cx21, .cx02, .cx12], fun r => rfl⟩
    · exact ⟨[.tr0, .tr1, .tr3, .cx02, .cx20, .cx12, .cx01, .cx21, .cx02, .cx12], fun r => rfl⟩
  · change Hall [13, 14, 15] _
    refine consH ?_ (consH ?_ (consH ?_ (nilH)))
    · exact ⟨[.tr2, .tr3], fun r => rfl⟩
    · exact ⟨[.tr2, .tr3, .cx01, .cx10, .cx01], fun r => rfl⟩
    · exact ⟨[.tr2, .tr3, .cx10, .cx01], fun r => rfl⟩
  · change Hall [14, 15] _
    refine consH ?_ (consH ?_ (nilH))
    · exact ⟨[.tr0, .tr2, .tr3, .cx10, .cx01], fun r => rfl⟩
    · exact ⟨[.tr0, .tr2, .tr3, .cx01, .cx10, .cx01], fun r => rfl⟩
  · change Hall [15] _
    refine consH ?_ (nilH)
    · exact ⟨[.tr1, .tr2, .tr3], fun r => rfl⟩
  · exact nilH

end BW16Half2
