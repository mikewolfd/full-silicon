import BW16InteriorCoverDefs

namespace BW16Half2

set_option maxRecDepth 16384
set_option maxHeartbeats 4000000

private theorem signImage0 : ∃ ms, shell12Row baseSupport 0 0 =
    movedAnchor ms (shell12Row baseSupport 0 0) := ⟨[], rfl⟩

private theorem signImage1 : ∃ ms, shell12Row baseSupport 0 1 =
    movedAnchor ms (shell12Row baseSupport 0 0) := ⟨[.sg0, .sg1, .sg2, .sg3, .sg01, .sg02, .sg12], rfl⟩

private theorem signImage2 : ∃ ms, shell12Row baseSupport 0 2 =
    movedAnchor ms (shell12Row baseSupport 0 0) := ⟨[.sg0, .sg01, .sg02], rfl⟩

private theorem signImage3 : ∃ ms, shell12Row baseSupport 0 3 =
    movedAnchor ms (shell12Row baseSupport 0 0) := ⟨[.sg1, .sg2, .sg3, .sg12], rfl⟩

private theorem signImage4 : ∃ ms, shell12Row baseSupport 0 4 =
    movedAnchor ms (shell12Row baseSupport 0 0) := ⟨[.sg1, .sg01, .sg12], rfl⟩

private theorem signImage5 : ∃ ms, shell12Row baseSupport 0 5 =
    movedAnchor ms (shell12Row baseSupport 0 0) := ⟨[.sg0, .sg2, .sg3, .sg02], rfl⟩

private theorem signImage6 : ∃ ms, shell12Row baseSupport 0 6 =
    movedAnchor ms (shell12Row baseSupport 0 0) := ⟨[.sg0, .sg1, .sg02, .sg12], rfl⟩

private theorem signImage7 : ∃ ms, shell12Row baseSupport 0 7 =
    movedAnchor ms (shell12Row baseSupport 0 0) := ⟨[.sg2, .sg3, .sg01], rfl⟩

private theorem signImage8 : ∃ ms, shell12Row baseSupport 0 8 =
    movedAnchor ms (shell12Row baseSupport 0 0) := ⟨[.sg01], rfl⟩

private theorem signImage9 : ∃ ms, shell12Row baseSupport 0 9 =
    movedAnchor ms (shell12Row baseSupport 0 0) := ⟨[.sg0, .sg1, .sg2, .sg3, .sg02, .sg12], rfl⟩

private theorem signImage10 : ∃ ms, shell12Row baseSupport 0 10 =
    movedAnchor ms (shell12Row baseSupport 0 0) := ⟨[.sg0, .sg02], rfl⟩

private theorem signImage11 : ∃ ms, shell12Row baseSupport 0 11 =
    movedAnchor ms (shell12Row baseSupport 0 0) := ⟨[.sg1, .sg2, .sg3, .sg01, .sg12], rfl⟩

private theorem signImage12 : ∃ ms, shell12Row baseSupport 0 12 =
    movedAnchor ms (shell12Row baseSupport 0 0) := ⟨[.sg1, .sg12], rfl⟩

private theorem signImage13 : ∃ ms, shell12Row baseSupport 0 13 =
    movedAnchor ms (shell12Row baseSupport 0 0) := ⟨[.sg0, .sg2, .sg3, .sg01, .sg02], rfl⟩

private theorem signImage14 : ∃ ms, shell12Row baseSupport 0 14 =
    movedAnchor ms (shell12Row baseSupport 0 0) := ⟨[.sg0, .sg1, .sg01, .sg02, .sg12], rfl⟩

private theorem signImage15 : ∃ ms, shell12Row baseSupport 0 15 =
    movedAnchor ms (shell12Row baseSupport 0 0) := ⟨[.sg2, .sg3], rfl⟩

private theorem signImage16 : ∃ ms, shell12Row baseSupport 0 16 =
    movedAnchor ms (shell12Row baseSupport 0 0) := ⟨[.sg2, .sg02, .sg12], rfl⟩

private theorem signImage17 : ∃ ms, shell12Row baseSupport 0 17 =
    movedAnchor ms (shell12Row baseSupport 0 0) := ⟨[.sg0, .sg1, .sg3, .sg01], rfl⟩

private theorem signImage18 : ∃ ms, shell12Row baseSupport 0 18 =
    movedAnchor ms (shell12Row baseSupport 0 0) := ⟨[.sg0, .sg2, .sg01, .sg12], rfl⟩

private theorem signImage19 : ∃ ms, shell12Row baseSupport 0 19 =
    movedAnchor ms (shell12Row baseSupport 0 0) := ⟨[.sg1, .sg3, .sg02], rfl⟩

private theorem signImage20 : ∃ ms, shell12Row baseSupport 0 20 =
    movedAnchor ms (shell12Row baseSupport 0 0) := ⟨[.sg1, .sg2, .sg01, .sg02], rfl⟩

private theorem signImage21 : ∃ ms, shell12Row baseSupport 0 21 =
    movedAnchor ms (shell12Row baseSupport 0 0) := ⟨[.sg0, .sg3, .sg12], rfl⟩

private theorem signImage22 : ∃ ms, shell12Row baseSupport 0 22 =
    movedAnchor ms (shell12Row baseSupport 0 0) := ⟨[.sg0, .sg1, .sg2], rfl⟩

private theorem signImage23 : ∃ ms, shell12Row baseSupport 0 23 =
    movedAnchor ms (shell12Row baseSupport 0 0) := ⟨[.sg3, .sg01, .sg02, .sg12], rfl⟩

private theorem signImage24 : ∃ ms, shell12Row baseSupport 0 24 =
    movedAnchor ms (shell12Row baseSupport 0 0) := ⟨[.sg2, .sg01, .sg02, .sg12], rfl⟩

private theorem signImage25 : ∃ ms, shell12Row baseSupport 0 25 =
    movedAnchor ms (shell12Row baseSupport 0 0) := ⟨[.sg0, .sg1, .sg3], rfl⟩

private theorem signImage26 : ∃ ms, shell12Row baseSupport 0 26 =
    movedAnchor ms (shell12Row baseSupport 0 0) := ⟨[.sg0, .sg2, .sg12], rfl⟩

private theorem signImage27 : ∃ ms, shell12Row baseSupport 0 27 =
    movedAnchor ms (shell12Row baseSupport 0 0) := ⟨[.sg1, .sg3, .sg01, .sg02], rfl⟩

private theorem signImage28 : ∃ ms, shell12Row baseSupport 0 28 =
    movedAnchor ms (shell12Row baseSupport 0 0) := ⟨[.sg1, .sg2, .sg02], rfl⟩

private theorem signImage29 : ∃ ms, shell12Row baseSupport 0 29 =
    movedAnchor ms (shell12Row baseSupport 0 0) := ⟨[.sg0, .sg3, .sg01, .sg12], rfl⟩

private theorem signImage30 : ∃ ms, shell12Row baseSupport 0 30 =
    movedAnchor ms (shell12Row baseSupport 0 0) := ⟨[.sg0, .sg1, .sg2, .sg01], rfl⟩

private theorem signImage31 : ∃ ms, shell12Row baseSupport 0 31 =
    movedAnchor ms (shell12Row baseSupport 0 0) := ⟨[.sg3, .sg02, .sg12], rfl⟩

private theorem signImage32 : ∃ ms, shell12Row baseSupport 0 32 =
    movedAnchor ms (shell12Row baseSupport 0 0) := ⟨[.sg02], rfl⟩

private theorem signImage33 : ∃ ms, shell12Row baseSupport 0 33 =
    movedAnchor ms (shell12Row baseSupport 0 0) := ⟨[.sg0, .sg1, .sg2, .sg3, .sg01, .sg12], rfl⟩

private theorem signImage34 : ∃ ms, shell12Row baseSupport 0 34 =
    movedAnchor ms (shell12Row baseSupport 0 0) := ⟨[.sg0, .sg01], rfl⟩

private theorem signImage35 : ∃ ms, shell12Row baseSupport 0 35 =
    movedAnchor ms (shell12Row baseSupport 0 0) := ⟨[.sg1, .sg2, .sg3, .sg02, .sg12], rfl⟩

private theorem signImage36 : ∃ ms, shell12Row baseSupport 0 36 =
    movedAnchor ms (shell12Row baseSupport 0 0) := ⟨[.sg1, .sg01, .sg02, .sg12], rfl⟩

private theorem signImage37 : ∃ ms, shell12Row baseSupport 0 37 =
    movedAnchor ms (shell12Row baseSupport 0 0) := ⟨[.sg0, .sg2, .sg3], rfl⟩

private theorem signImage38 : ∃ ms, shell12Row baseSupport 0 38 =
    movedAnchor ms (shell12Row baseSupport 0 0) := ⟨[.sg0, .sg1, .sg12], rfl⟩

private theorem signImage39 : ∃ ms, shell12Row baseSupport 0 39 =
    movedAnchor ms (shell12Row baseSupport 0 0) := ⟨[.sg2, .sg3, .sg01, .sg02], rfl⟩

private theorem signImage40 : ∃ ms, shell12Row baseSupport 0 40 =
    movedAnchor ms (shell12Row baseSupport 0 0) := ⟨[.sg01, .sg02], rfl⟩

private theorem signImage41 : ∃ ms, shell12Row baseSupport 0 41 =
    movedAnchor ms (shell12Row baseSupport 0 0) := ⟨[.sg0, .sg1, .sg2, .sg3, .sg12], rfl⟩

private theorem signImage42 : ∃ ms, shell12Row baseSupport 0 42 =
    movedAnchor ms (shell12Row baseSupport 0 0) := ⟨[.sg0], rfl⟩

private theorem signImage43 : ∃ ms, shell12Row baseSupport 0 43 =
    movedAnchor ms (shell12Row baseSupport 0 0) := ⟨[.sg1, .sg2, .sg3, .sg01, .sg02, .sg12], rfl⟩

private theorem signImage44 : ∃ ms, shell12Row baseSupport 0 44 =
    movedAnchor ms (shell12Row baseSupport 0 0) := ⟨[.sg1, .sg02, .sg12], rfl⟩

private theorem signImage45 : ∃ ms, shell12Row baseSupport 0 45 =
    movedAnchor ms (shell12Row baseSupport 0 0) := ⟨[.sg0, .sg2, .sg3, .sg01], rfl⟩

private theorem signImage46 : ∃ ms, shell12Row baseSupport 0 46 =
    movedAnchor ms (shell12Row baseSupport 0 0) := ⟨[.sg0, .sg1, .sg01, .sg12], rfl⟩

private theorem signImage47 : ∃ ms, shell12Row baseSupport 0 47 =
    movedAnchor ms (shell12Row baseSupport 0 0) := ⟨[.sg2, .sg3, .sg02], rfl⟩

private theorem signImage48 : ∃ ms, shell12Row baseSupport 0 48 =
    movedAnchor ms (shell12Row baseSupport 0 0) := ⟨[.sg2, .sg12], rfl⟩

private theorem signImage49 : ∃ ms, shell12Row baseSupport 0 49 =
    movedAnchor ms (shell12Row baseSupport 0 0) := ⟨[.sg0, .sg1, .sg3, .sg01, .sg02], rfl⟩

private theorem signImage50 : ∃ ms, shell12Row baseSupport 0 50 =
    movedAnchor ms (shell12Row baseSupport 0 0) := ⟨[.sg0, .sg2, .sg01, .sg02, .sg12], rfl⟩

private theorem signImage51 : ∃ ms, shell12Row baseSupport 0 51 =
    movedAnchor ms (shell12Row baseSupport 0 0) := ⟨[.sg1, .sg3], rfl⟩

private theorem signImage52 : ∃ ms, shell12Row baseSupport 0 52 =
    movedAnchor ms (shell12Row baseSupport 0 0) := ⟨[.sg1, .sg2, .sg01], rfl⟩

private theorem signImage53 : ∃ ms, shell12Row baseSupport 0 53 =
    movedAnchor ms (shell12Row baseSupport 0 0) := ⟨[.sg0, .sg3, .sg02, .sg12], rfl⟩

private theorem signImage54 : ∃ ms, shell12Row baseSupport 0 54 =
    movedAnchor ms (shell12Row baseSupport 0 0) := ⟨[.sg0, .sg1, .sg2, .sg02], rfl⟩

private theorem signImage55 : ∃ ms, shell12Row baseSupport 0 55 =
    movedAnchor ms (shell12Row baseSupport 0 0) := ⟨[.sg3, .sg01, .sg12], rfl⟩

private theorem signImage56 : ∃ ms, shell12Row baseSupport 0 56 =
    movedAnchor ms (shell12Row baseSupport 0 0) := ⟨[.sg2, .sg01, .sg12], rfl⟩

private theorem signImage57 : ∃ ms, shell12Row baseSupport 0 57 =
    movedAnchor ms (shell12Row baseSupport 0 0) := ⟨[.sg0, .sg1, .sg3, .sg02], rfl⟩

private theorem signImage58 : ∃ ms, shell12Row baseSupport 0 58 =
    movedAnchor ms (shell12Row baseSupport 0 0) := ⟨[.sg0, .sg2, .sg02, .sg12], rfl⟩

private theorem signImage59 : ∃ ms, shell12Row baseSupport 0 59 =
    movedAnchor ms (shell12Row baseSupport 0 0) := ⟨[.sg1, .sg3, .sg01], rfl⟩

private theorem signImage60 : ∃ ms, shell12Row baseSupport 0 60 =
    movedAnchor ms (shell12Row baseSupport 0 0) := ⟨[.sg1, .sg2], rfl⟩

private theorem signImage61 : ∃ ms, shell12Row baseSupport 0 61 =
    movedAnchor ms (shell12Row baseSupport 0 0) := ⟨[.sg0, .sg3, .sg01, .sg02, .sg12], rfl⟩

private theorem signImage62 : ∃ ms, shell12Row baseSupport 0 62 =
    movedAnchor ms (shell12Row baseSupport 0 0) := ⟨[.sg0, .sg1, .sg2, .sg01, .sg02], rfl⟩

private theorem signImage63 : ∃ ms, shell12Row baseSupport 0 63 =
    movedAnchor ms (shell12Row baseSupport 0 0) := ⟨[.sg3, .sg12], rfl⟩

private theorem signImage64 : ∃ ms, shell12Row baseSupport 0 64 =
    movedAnchor ms (shell12Row baseSupport 0 0) := ⟨[.sg12], rfl⟩

private theorem signImage65 : ∃ ms, shell12Row baseSupport 0 65 =
    movedAnchor ms (shell12Row baseSupport 0 0) := ⟨[.sg0, .sg1, .sg2, .sg3, .sg01, .sg02], rfl⟩

private theorem signImage66 : ∃ ms, shell12Row baseSupport 0 66 =
    movedAnchor ms (shell12Row baseSupport 0 0) := ⟨[.sg0, .sg01, .sg02, .sg12], rfl⟩

private theorem signImage67 : ∃ ms, shell12Row baseSupport 0 67 =
    movedAnchor ms (shell12Row baseSupport 0 0) := ⟨[.sg1, .sg2, .sg3], rfl⟩

private theorem signImage68 : ∃ ms, shell12Row baseSupport 0 68 =
    movedAnchor ms (shell12Row baseSupport 0 0) := ⟨[.sg1, .sg01], rfl⟩

private theorem signImage69 : ∃ ms, shell12Row baseSupport 0 69 =
    movedAnchor ms (shell12Row baseSupport 0 0) := ⟨[.sg0, .sg2, .sg3, .sg02, .sg12], rfl⟩

private theorem signImage70 : ∃ ms, shell12Row baseSupport 0 70 =
    movedAnchor ms (shell12Row baseSupport 0 0) := ⟨[.sg0, .sg1, .sg02], rfl⟩

private theorem signImage71 : ∃ ms, shell12Row baseSupport 0 71 =
    movedAnchor ms (shell12Row baseSupport 0 0) := ⟨[.sg2, .sg3, .sg01, .sg12], rfl⟩

private theorem signImage72 : ∃ ms, shell12Row baseSupport 0 72 =
    movedAnchor ms (shell12Row baseSupport 0 0) := ⟨[.sg01, .sg12], rfl⟩

private theorem signImage73 : ∃ ms, shell12Row baseSupport 0 73 =
    movedAnchor ms (shell12Row baseSupport 0 0) := ⟨[.sg0, .sg1, .sg2, .sg3, .sg02], rfl⟩

private theorem signImage74 : ∃ ms, shell12Row baseSupport 0 74 =
    movedAnchor ms (shell12Row baseSupport 0 0) := ⟨[.sg0, .sg02, .sg12], rfl⟩

private theorem signImage75 : ∃ ms, shell12Row baseSupport 0 75 =
    movedAnchor ms (shell12Row baseSupport 0 0) := ⟨[.sg1, .sg2, .sg3, .sg01], rfl⟩

private theorem signImage76 : ∃ ms, shell12Row baseSupport 0 76 =
    movedAnchor ms (shell12Row baseSupport 0 0) := ⟨[.sg1], rfl⟩

private theorem signImage77 : ∃ ms, shell12Row baseSupport 0 77 =
    movedAnchor ms (shell12Row baseSupport 0 0) := ⟨[.sg0, .sg2, .sg3, .sg01, .sg02, .sg12], rfl⟩

private theorem signImage78 : ∃ ms, shell12Row baseSupport 0 78 =
    movedAnchor ms (shell12Row baseSupport 0 0) := ⟨[.sg0, .sg1, .sg01, .sg02], rfl⟩

private theorem signImage79 : ∃ ms, shell12Row baseSupport 0 79 =
    movedAnchor ms (shell12Row baseSupport 0 0) := ⟨[.sg2, .sg3, .sg12], rfl⟩

private theorem signImage80 : ∃ ms, shell12Row baseSupport 0 80 =
    movedAnchor ms (shell12Row baseSupport 0 0) := ⟨[.sg2, .sg02], rfl⟩

private theorem signImage81 : ∃ ms, shell12Row baseSupport 0 81 =
    movedAnchor ms (shell12Row baseSupport 0 0) := ⟨[.sg0, .sg1, .sg3, .sg01, .sg12], rfl⟩

private theorem signImage82 : ∃ ms, shell12Row baseSupport 0 82 =
    movedAnchor ms (shell12Row baseSupport 0 0) := ⟨[.sg0, .sg2, .sg01], rfl⟩

private theorem signImage83 : ∃ ms, shell12Row baseSupport 0 83 =
    movedAnchor ms (shell12Row baseSupport 0 0) := ⟨[.sg1, .sg3, .sg02, .sg12], rfl⟩

private theorem signImage84 : ∃ ms, shell12Row baseSupport 0 84 =
    movedAnchor ms (shell12Row baseSupport 0 0) := ⟨[.sg1, .sg2, .sg01, .sg02, .sg12], rfl⟩

private theorem signImage85 : ∃ ms, shell12Row baseSupport 0 85 =
    movedAnchor ms (shell12Row baseSupport 0 0) := ⟨[.sg0, .sg3], rfl⟩

private theorem signImage86 : ∃ ms, shell12Row baseSupport 0 86 =
    movedAnchor ms (shell12Row baseSupport 0 0) := ⟨[.sg0, .sg1, .sg2, .sg12], rfl⟩

private theorem signImage87 : ∃ ms, shell12Row baseSupport 0 87 =
    movedAnchor ms (shell12Row baseSupport 0 0) := ⟨[.sg3, .sg01, .sg02], rfl⟩

private theorem signImage88 : ∃ ms, shell12Row baseSupport 0 88 =
    movedAnchor ms (shell12Row baseSupport 0 0) := ⟨[.sg2, .sg01, .sg02], rfl⟩

private theorem signImage89 : ∃ ms, shell12Row baseSupport 0 89 =
    movedAnchor ms (shell12Row baseSupport 0 0) := ⟨[.sg0, .sg1, .sg3, .sg12], rfl⟩

private theorem signImage90 : ∃ ms, shell12Row baseSupport 0 90 =
    movedAnchor ms (shell12Row baseSupport 0 0) := ⟨[.sg0, .sg2], rfl⟩

private theorem signImage91 : ∃ ms, shell12Row baseSupport 0 91 =
    movedAnchor ms (shell12Row baseSupport 0 0) := ⟨[.sg1, .sg3, .sg01, .sg02, .sg12], rfl⟩

private theorem signImage92 : ∃ ms, shell12Row baseSupport 0 92 =
    movedAnchor ms (shell12Row baseSupport 0 0) := ⟨[.sg1, .sg2, .sg02, .sg12], rfl⟩

private theorem signImage93 : ∃ ms, shell12Row baseSupport 0 93 =
    movedAnchor ms (shell12Row baseSupport 0 0) := ⟨[.sg0, .sg3, .sg01], rfl⟩

private theorem signImage94 : ∃ ms, shell12Row baseSupport 0 94 =
    movedAnchor ms (shell12Row baseSupport 0 0) := ⟨[.sg0, .sg1, .sg2, .sg01, .sg12], rfl⟩

private theorem signImage95 : ∃ ms, shell12Row baseSupport 0 95 =
    movedAnchor ms (shell12Row baseSupport 0 0) := ⟨[.sg3, .sg02], rfl⟩

private theorem signImage96 : ∃ ms, shell12Row baseSupport 0 96 =
    movedAnchor ms (shell12Row baseSupport 0 0) := ⟨[.sg02, .sg12], rfl⟩

private theorem signImage97 : ∃ ms, shell12Row baseSupport 0 97 =
    movedAnchor ms (shell12Row baseSupport 0 0) := ⟨[.sg0, .sg1, .sg2, .sg3, .sg01], rfl⟩

private theorem signImage98 : ∃ ms, shell12Row baseSupport 0 98 =
    movedAnchor ms (shell12Row baseSupport 0 0) := ⟨[.sg0, .sg01, .sg12], rfl⟩

private theorem signImage99 : ∃ ms, shell12Row baseSupport 0 99 =
    movedAnchor ms (shell12Row baseSupport 0 0) := ⟨[.sg1, .sg2, .sg3, .sg02], rfl⟩

private theorem signImage100 : ∃ ms, shell12Row baseSupport 0 100 =
    movedAnchor ms (shell12Row baseSupport 0 0) := ⟨[.sg1, .sg01, .sg02], rfl⟩

private theorem signImage101 : ∃ ms, shell12Row baseSupport 0 101 =
    movedAnchor ms (shell12Row baseSupport 0 0) := ⟨[.sg0, .sg2, .sg3, .sg12], rfl⟩

private theorem signImage102 : ∃ ms, shell12Row baseSupport 0 102 =
    movedAnchor ms (shell12Row baseSupport 0 0) := ⟨[.sg0, .sg1], rfl⟩

private theorem signImage103 : ∃ ms, shell12Row baseSupport 0 103 =
    movedAnchor ms (shell12Row baseSupport 0 0) := ⟨[.sg2, .sg3, .sg01, .sg02, .sg12], rfl⟩

private theorem signImage104 : ∃ ms, shell12Row baseSupport 0 104 =
    movedAnchor ms (shell12Row baseSupport 0 0) := ⟨[.sg01, .sg02, .sg12], rfl⟩

private theorem signImage105 : ∃ ms, shell12Row baseSupport 0 105 =
    movedAnchor ms (shell12Row baseSupport 0 0) := ⟨[.sg0, .sg1, .sg2, .sg3], rfl⟩

private theorem signImage106 : ∃ ms, shell12Row baseSupport 0 106 =
    movedAnchor ms (shell12Row baseSupport 0 0) := ⟨[.sg0, .sg12], rfl⟩

private theorem signImage107 : ∃ ms, shell12Row baseSupport 0 107 =
    movedAnchor ms (shell12Row baseSupport 0 0) := ⟨[.sg1, .sg2, .sg3, .sg01, .sg02], rfl⟩

private theorem signImage108 : ∃ ms, shell12Row baseSupport 0 108 =
    movedAnchor ms (shell12Row baseSupport 0 0) := ⟨[.sg1, .sg02], rfl⟩

private theorem signImage109 : ∃ ms, shell12Row baseSupport 0 109 =
    movedAnchor ms (shell12Row baseSupport 0 0) := ⟨[.sg0, .sg2, .sg3, .sg01, .sg12], rfl⟩

private theorem signImage110 : ∃ ms, shell12Row baseSupport 0 110 =
    movedAnchor ms (shell12Row baseSupport 0 0) := ⟨[.sg0, .sg1, .sg01], rfl⟩

private theorem signImage111 : ∃ ms, shell12Row baseSupport 0 111 =
    movedAnchor ms (shell12Row baseSupport 0 0) := ⟨[.sg2, .sg3, .sg02, .sg12], rfl⟩

private theorem signImage112 : ∃ ms, shell12Row baseSupport 0 112 =
    movedAnchor ms (shell12Row baseSupport 0 0) := ⟨[.sg2], rfl⟩

private theorem signImage113 : ∃ ms, shell12Row baseSupport 0 113 =
    movedAnchor ms (shell12Row baseSupport 0 0) := ⟨[.sg0, .sg1, .sg3, .sg01, .sg02, .sg12], rfl⟩

private theorem signImage114 : ∃ ms, shell12Row baseSupport 0 114 =
    movedAnchor ms (shell12Row baseSupport 0 0) := ⟨[.sg0, .sg2, .sg01, .sg02], rfl⟩

private theorem signImage115 : ∃ ms, shell12Row baseSupport 0 115 =
    movedAnchor ms (shell12Row baseSupport 0 0) := ⟨[.sg1, .sg3, .sg12], rfl⟩

private theorem signImage116 : ∃ ms, shell12Row baseSupport 0 116 =
    movedAnchor ms (shell12Row baseSupport 0 0) := ⟨[.sg1, .sg2, .sg01, .sg12], rfl⟩

private theorem signImage117 : ∃ ms, shell12Row baseSupport 0 117 =
    movedAnchor ms (shell12Row baseSupport 0 0) := ⟨[.sg0, .sg3, .sg02], rfl⟩

private theorem signImage118 : ∃ ms, shell12Row baseSupport 0 118 =
    movedAnchor ms (shell12Row baseSupport 0 0) := ⟨[.sg0, .sg1, .sg2, .sg02, .sg12], rfl⟩

private theorem signImage119 : ∃ ms, shell12Row baseSupport 0 119 =
    movedAnchor ms (shell12Row baseSupport 0 0) := ⟨[.sg3, .sg01], rfl⟩

private theorem signImage120 : ∃ ms, shell12Row baseSupport 0 120 =
    movedAnchor ms (shell12Row baseSupport 0 0) := ⟨[.sg2, .sg01], rfl⟩

private theorem signImage121 : ∃ ms, shell12Row baseSupport 0 121 =
    movedAnchor ms (shell12Row baseSupport 0 0) := ⟨[.sg0, .sg1, .sg3, .sg02, .sg12], rfl⟩

private theorem signImage122 : ∃ ms, shell12Row baseSupport 0 122 =
    movedAnchor ms (shell12Row baseSupport 0 0) := ⟨[.sg0, .sg2, .sg02], rfl⟩

private theorem signImage123 : ∃ ms, shell12Row baseSupport 0 123 =
    movedAnchor ms (shell12Row baseSupport 0 0) := ⟨[.sg1, .sg3, .sg01, .sg12], rfl⟩

private theorem signImage124 : ∃ ms, shell12Row baseSupport 0 124 =
    movedAnchor ms (shell12Row baseSupport 0 0) := ⟨[.sg1, .sg2, .sg12], rfl⟩

private theorem signImage125 : ∃ ms, shell12Row baseSupport 0 125 =
    movedAnchor ms (shell12Row baseSupport 0 0) := ⟨[.sg0, .sg3, .sg01, .sg02], rfl⟩

private theorem signImage126 : ∃ ms, shell12Row baseSupport 0 126 =
    movedAnchor ms (shell12Row baseSupport 0 0) := ⟨[.sg0, .sg1, .sg2, .sg01, .sg02, .sg12], rfl⟩

private theorem signImage127 : ∃ ms, shell12Row baseSupport 0 127 =
    movedAnchor ms (shell12Row baseSupport 0 0) := ⟨[.sg3], rfl⟩

theorem signsCover12 : Hall (List.range 128) (fun b =>
    ∃ ms, shell12Row baseSupport 0 b = movedAnchor ms (shell12Row baseSupport 0 0)) := by
  change Hall [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23, 24, 25, 26, 27, 28, 29, 30, 31, 32, 33, 34, 35, 36, 37, 38, 39, 40, 41, 42, 43, 44, 45, 46, 47, 48, 49, 50, 51, 52, 53, 54, 55, 56, 57, 58, 59, 60, 61, 62, 63, 64, 65, 66, 67, 68, 69, 70, 71, 72, 73, 74, 75, 76, 77, 78, 79, 80, 81, 82, 83, 84, 85, 86, 87, 88, 89, 90, 91, 92, 93, 94, 95, 96, 97, 98, 99, 100, 101, 102, 103, 104, 105, 106, 107, 108, 109, 110, 111, 112, 113, 114, 115, 116, 117, 118, 119, 120, 121, 122, 123, 124, 125, 126, 127] _
  refine consH ?_ (consH ?_ (consH ?_ (consH ?_ (consH ?_ (consH ?_ (consH ?_ (consH ?_ (consH ?_ (consH ?_ (consH ?_ (consH ?_ (consH ?_ (consH ?_ (consH ?_ (consH ?_ (consH ?_ (consH ?_ (consH ?_ (consH ?_ (consH ?_ (consH ?_ (consH ?_ (consH ?_ (consH ?_ (consH ?_ (consH ?_ (consH ?_ (consH ?_ (consH ?_ (consH ?_ (consH ?_ (consH ?_ (consH ?_ (consH ?_ (consH ?_ (consH ?_ (consH ?_ (consH ?_ (consH ?_ (consH ?_ (consH ?_ (consH ?_ (consH ?_ (consH ?_ (consH ?_ (consH ?_ (consH ?_ (consH ?_ (consH ?_ (consH ?_ (consH ?_ (consH ?_ (consH ?_ (consH ?_ (consH ?_ (consH ?_ (consH ?_ (consH ?_ (consH ?_ (consH ?_ (consH ?_ (consH ?_ (consH ?_ (consH ?_ (consH ?_ (consH ?_ (consH ?_ (consH ?_ (consH ?_ (consH ?_ (consH ?_ (consH ?_ (consH ?_ (consH ?_ (consH ?_ (consH ?_ (consH ?_ (consH ?_ (consH ?_ (consH ?_ (consH ?_ (consH ?_ (consH ?_ (consH ?_ (consH ?_ (consH ?_ (consH ?_ (consH ?_ (consH ?_ (consH ?_ (consH ?_ (consH ?_ (consH ?_ (consH ?_ (consH ?_ (consH ?_ (consH ?_ (consH ?_ (consH ?_ (consH ?_ (consH ?_ (consH ?_ (consH ?_ (consH ?_ (consH ?_ (consH ?_ (consH ?_ (consH ?_ (consH ?_ (consH ?_ (consH ?_ (consH ?_ (consH ?_ (consH ?_ (consH ?_ (consH ?_ (consH ?_ (consH ?_ (consH ?_ (consH ?_ (consH ?_ (consH ?_ (consH ?_ (consH ?_ (consH ?_ (consH ?_ (consH ?_ (nilH))))))))))))))))))))))))))))))))))))))))))))))))))))))))))))))))))))))))))))))))))))))))))))))))))))))))))))))))))))))))))))))))
  · exact signImage0
  · exact signImage1
  · exact signImage2
  · exact signImage3
  · exact signImage4
  · exact signImage5
  · exact signImage6
  · exact signImage7
  · exact signImage8
  · exact signImage9
  · exact signImage10
  · exact signImage11
  · exact signImage12
  · exact signImage13
  · exact signImage14
  · exact signImage15
  · exact signImage16
  · exact signImage17
  · exact signImage18
  · exact signImage19
  · exact signImage20
  · exact signImage21
  · exact signImage22
  · exact signImage23
  · exact signImage24
  · exact signImage25
  · exact signImage26
  · exact signImage27
  · exact signImage28
  · exact signImage29
  · exact signImage30
  · exact signImage31
  · exact signImage32
  · exact signImage33
  · exact signImage34
  · exact signImage35
  · exact signImage36
  · exact signImage37
  · exact signImage38
  · exact signImage39
  · exact signImage40
  · exact signImage41
  · exact signImage42
  · exact signImage43
  · exact signImage44
  · exact signImage45
  · exact signImage46
  · exact signImage47
  · exact signImage48
  · exact signImage49
  · exact signImage50
  · exact signImage51
  · exact signImage52
  · exact signImage53
  · exact signImage54
  · exact signImage55
  · exact signImage56
  · exact signImage57
  · exact signImage58
  · exact signImage59
  · exact signImage60
  · exact signImage61
  · exact signImage62
  · exact signImage63
  · exact signImage64
  · exact signImage65
  · exact signImage66
  · exact signImage67
  · exact signImage68
  · exact signImage69
  · exact signImage70
  · exact signImage71
  · exact signImage72
  · exact signImage73
  · exact signImage74
  · exact signImage75
  · exact signImage76
  · exact signImage77
  · exact signImage78
  · exact signImage79
  · exact signImage80
  · exact signImage81
  · exact signImage82
  · exact signImage83
  · exact signImage84
  · exact signImage85
  · exact signImage86
  · exact signImage87
  · exact signImage88
  · exact signImage89
  · exact signImage90
  · exact signImage91
  · exact signImage92
  · exact signImage93
  · exact signImage94
  · exact signImage95
  · exact signImage96
  · exact signImage97
  · exact signImage98
  · exact signImage99
  · exact signImage100
  · exact signImage101
  · exact signImage102
  · exact signImage103
  · exact signImage104
  · exact signImage105
  · exact signImage106
  · exact signImage107
  · exact signImage108
  · exact signImage109
  · exact signImage110
  · exact signImage111
  · exact signImage112
  · exact signImage113
  · exact signImage114
  · exact signImage115
  · exact signImage116
  · exact signImage117
  · exact signImage118
  · exact signImage119
  · exact signImage120
  · exact signImage121
  · exact signImage122
  · exact signImage123
  · exact signImage124
  · exact signImage125
  · exact signImage126
  · exact signImage127

theorem supportCover12 : Hall rm14Weight8Supports (fun s => Hall (outerCoords s) (fun p =>
    ∃ ms, ∀ b, shell12Row s p b = movedAnchor ms (shell12Row baseSupport 0 b))) := by
  change Hall [[8, 9, 10, 11, 12, 13, 14, 15], [4, 5, 6, 7, 12, 13, 14, 15], [4, 5, 6, 7, 8, 9, 10, 11], [2, 3, 6, 7, 10, 11, 14, 15], [2, 3, 6, 7, 8, 9, 12, 13], [2, 3, 4, 5, 10, 11, 12, 13], [2, 3, 4, 5, 8, 9, 14, 15], [1, 3, 5, 7, 9, 11, 13, 15], [1, 3, 5, 7, 8, 10, 12, 14], [1, 3, 4, 6, 9, 11, 12, 14], [1, 3, 4, 6, 8, 10, 13, 15], [1, 2, 5, 6, 9, 10, 13, 14], [1, 2, 5, 6, 8, 11, 12, 15], [1, 2, 4, 7, 9, 10, 12, 15], [1, 2, 4, 7, 8, 11, 13, 14], [0, 1, 2, 3, 4, 5, 6, 7], [0, 1, 2, 3, 8, 9, 10, 11], [0, 1, 2, 3, 12, 13, 14, 15], [0, 1, 4, 5, 8, 9, 12, 13], [0, 1, 4, 5, 10, 11, 14, 15], [0, 1, 6, 7, 8, 9, 14, 15], [0, 1, 6, 7, 10, 11, 12, 13], [0, 2, 4, 6, 8, 10, 12, 14], [0, 2, 4, 6, 9, 11, 13, 15], [0, 2, 5, 7, 8, 10, 13, 15], [0, 2, 5, 7, 9, 11, 12, 14], [0, 3, 4, 7, 8, 11, 12, 15], [0, 3, 4, 7, 9, 10, 13, 14], [0, 3, 5, 6, 8, 11, 13, 14], [0, 3, 5, 6, 9, 10, 12, 15]] _
  refine consH ?_ (consH ?_ (consH ?_ (consH ?_ (consH ?_ (consH ?_ (consH ?_ (consH ?_ (consH ?_ (consH ?_ (consH ?_ (consH ?_ (consH ?_ (consH ?_ (consH ?_ (consH ?_ (consH ?_ (consH ?_ (consH ?_ (consH ?_ (consH ?_ (consH ?_ (consH ?_ (consH ?_ (consH ?_ (consH ?_ (consH ?_ (consH ?_ (consH ?_ (consH ?_ (nilH))))))))))))))))))))))))))))))
  · change Hall [0, 1, 2, 3, 4, 5, 6, 7] _
    refine consH ?_ (consH ?_ (consH ?_ (consH ?_ (consH ?_ (consH ?_ (consH ?_ (consH ?_ (nilH))))))))
    · exact ⟨[], fun b => rfl⟩
    · exact ⟨[.tr0, .cx03], fun b => rfl⟩
    · exact ⟨[.tr1, .cx13], fun b => rfl⟩
    · exact ⟨[.tr0, .tr1, .cx03, .cx13], fun b => rfl⟩
    · exact ⟨[.tr2, .cx23], fun b => rfl⟩
    · exact ⟨[.tr0, .tr2, .cx03, .cx23], fun b => rfl⟩
    · exact ⟨[.tr1, .tr2, .cx13, .cx23], fun b => rfl⟩
    · exact ⟨[.tr0, .tr1, .tr2, .cx03, .cx13, .cx23], fun b => rfl⟩
  · change Hall [0, 1, 2, 3, 8, 9, 10, 11] _
    refine consH ?_ (consH ?_ (consH ?_ (consH ?_ (consH ?_ (consH ?_ (consH ?_ (consH ?_ (nilH))))))))
    · exact ⟨[.cx23, .cx32, .cx23], fun b => rfl⟩
    · exact ⟨[.tr0, .cx23, .cx32, .cx03, .cx23], fun b => rfl⟩
    · exact ⟨[.tr1, .cx23, .cx32, .cx13, .cx23], fun b => rfl⟩
    · exact ⟨[.tr0, .tr1, .cx23, .cx32, .cx03, .cx13, .cx23], fun b => rfl⟩
    · exact ⟨[.tr3, .cx23, .cx32], fun b => rfl⟩
    · exact ⟨[.tr0, .tr3, .cx23, .cx32, .cx03], fun b => rfl⟩
    · exact ⟨[.tr1, .tr3, .cx23, .cx32, .cx13], fun b => rfl⟩
    · exact ⟨[.tr0, .tr1, .tr3, .cx23, .cx32, .cx03, .cx13], fun b => rfl⟩
  · change Hall [0, 1, 2, 3, 12, 13, 14, 15] _
    refine consH ?_ (consH ?_ (consH ?_ (consH ?_ (consH ?_ (consH ?_ (consH ?_ (consH ?_ (nilH))))))))
    · exact ⟨[.cx32, .cx23], fun b => rfl⟩
    · exact ⟨[.tr0, .cx32, .cx03, .cx23], fun b => rfl⟩
    · exact ⟨[.tr1, .cx32, .cx13, .cx23], fun b => rfl⟩
    · exact ⟨[.tr0, .tr1, .cx32, .cx03, .cx13, .cx23], fun b => rfl⟩
    · exact ⟨[.tr2, .tr3, .cx32], fun b => rfl⟩
    · exact ⟨[.tr0, .tr2, .tr3, .cx32, .cx03], fun b => rfl⟩
    · exact ⟨[.tr1, .tr2, .tr3, .cx32, .cx13], fun b => rfl⟩
    · exact ⟨[.tr0, .tr1, .tr2, .tr3, .cx32, .cx03, .cx13], fun b => rfl⟩
  · change Hall [0, 1, 4, 5, 8, 9, 12, 13] _
    refine consH ?_ (consH ?_ (consH ?_ (consH ?_ (consH ?_ (consH ?_ (consH ?_ (consH ?_ (nilH))))))))
    · exact ⟨[.cx12, .cx21, .cx23, .cx32, .cx13, .cx23], fun b => rfl⟩
    · exact ⟨[.tr0, .cx12, .cx21, .cx23, .cx32, .cx03, .cx13, .cx23], fun b => rfl⟩
    · exact ⟨[.tr2, .cx12, .cx21, .cx23, .cx32, .cx23], fun b => rfl⟩
    · exact ⟨[.tr0, .tr2, .cx12, .cx21, .cx23, .cx32, .cx03, .cx23], fun b => rfl⟩
    · exact ⟨[.tr3, .cx12, .cx21, .cx23, .cx32, .cx13], fun b => rfl⟩
    · exact ⟨[.tr0, .tr3, .cx12, .cx21, .cx23, .cx32, .cx03, .cx13], fun b => rfl⟩
    · exact ⟨[.tr2, .tr3, .cx12, .cx21, .cx23, .cx32], fun b => rfl⟩
    · exact ⟨[.tr0, .tr2, .tr3, .cx12, .cx21, .cx23, .cx32, .cx03], fun b => rfl⟩
  · change Hall [0, 1, 4, 5, 10, 11, 14, 15] _
    refine consH ?_ (consH ?_ (consH ?_ (consH ?_ (consH ?_ (consH ?_ (consH ?_ (consH ?_ (nilH))))))))
    · exact ⟨[.cx12, .cx21, .cx12, .cx32, .cx23], fun b => rfl⟩
    · exact ⟨[.tr0, .cx12, .cx21, .cx12, .cx32, .cx03, .cx23], fun b => rfl⟩
    · exact ⟨[.tr2, .cx12, .cx21, .cx12, .cx32, .cx13, .cx23], fun b => rfl⟩
    · exact ⟨[.tr0, .tr2, .cx12, .cx21, .cx12, .cx32, .cx03, .cx13, .cx23], fun b => rfl⟩
    · exact ⟨[.tr1, .tr3, .cx12, .cx21, .cx12, .cx32], fun b => rfl⟩
    · exact ⟨[.tr0, .tr1, .tr3, .cx12, .cx21, .cx12, .cx32, .cx03], fun b => rfl⟩
    · exact ⟨[.tr1, .tr2, .tr3, .cx12, .cx21, .cx12, .cx32, .cx13], fun b => rfl⟩
    · exact ⟨[.tr0, .tr1, .tr2, .tr3, .cx12, .cx21, .cx12, .cx32, .cx03, .cx13], fun b => rfl⟩
  · change Hall [0, 1, 6, 7, 8, 9, 14, 15] _
    refine consH ?_ (consH ?_ (consH ?_ (consH ?_ (consH ?_ (consH ?_ (consH ?_ (consH ?_ (nilH))))))))
    · exact ⟨[.cx21, .cx23, .cx32, .cx13, .cx23], fun b => rfl⟩
    · exact ⟨[.tr0, .cx21, .cx23, .cx32, .cx03, .cx13, .cx23], fun b => rfl⟩
    · exact ⟨[.tr1, .tr2, .cx21, .cx23, .cx32, .cx23], fun b => rfl⟩
    · exact ⟨[.tr0, .tr1, .tr2, .cx21, .cx23, .cx32, .cx03, .cx23], fun b => rfl⟩
    · exact ⟨[.tr3, .cx21, .cx23, .cx32, .cx13], fun b => rfl⟩
    · exact ⟨[.tr0, .tr3, .cx21, .cx23, .cx32, .cx03, .cx13], fun b => rfl⟩
    · exact ⟨[.tr1, .tr2, .tr3, .cx21, .cx23, .cx32], fun b => rfl⟩
    · exact ⟨[.tr0, .tr1, .tr2, .tr3, .cx21, .cx23, .cx32, .cx03], fun b => rfl⟩
  · change Hall [0, 1, 6, 7, 10, 11, 12, 13] _
    refine consH ?_ (consH ?_ (consH ?_ (consH ?_ (consH ?_ (consH ?_ (consH ?_ (consH ?_ (nilH))))))))
    · exact ⟨[.cx21, .cx12, .cx32, .cx23], fun b => rfl⟩
    · exact ⟨[.tr0, .cx21, .cx12, .cx32, .cx03, .cx23], fun b => rfl⟩
    · exact ⟨[.tr1, .tr2, .cx21, .cx12, .cx32, .cx13, .cx23], fun b => rfl⟩
    · exact ⟨[.tr0, .tr1, .tr2, .cx21, .cx12, .cx32, .cx03, .cx13, .cx23], fun b => rfl⟩
    · exact ⟨[.tr1, .tr3, .cx21, .cx12, .cx32], fun b => rfl⟩
    · exact ⟨[.tr0, .tr1, .tr3, .cx21, .cx12, .cx32, .cx03], fun b => rfl⟩
    · exact ⟨[.tr2, .tr3, .cx21, .cx12, .cx32, .cx13], fun b => rfl⟩
    · exact ⟨[.tr0, .tr2, .tr3, .cx21, .cx12, .cx32, .cx03, .cx13], fun b => rfl⟩
  · change Hall [0, 2, 4, 6, 8, 10, 12, 14] _
    refine consH ?_ (consH ?_ (consH ?_ (consH ?_ (consH ?_ (consH ?_ (consH ?_ (consH ?_ (nilH))))))))
    · exact ⟨[.cx01, .cx10, .cx12, .cx21, .cx23, .cx32, .cx03, .cx13, .cx23], fun b => rfl⟩
    · exact ⟨[.tr1, .cx01, .cx10, .cx12, .cx21, .cx23, .cx32, .cx13, .cx23], fun b => rfl⟩
    · exact ⟨[.tr2, .cx01, .cx10, .cx12, .cx21, .cx23, .cx32, .cx03, .cx23], fun b => rfl⟩
    · exact ⟨[.tr1, .tr2, .cx01, .cx10, .cx12, .cx21, .cx23, .cx32, .cx23], fun b => rfl⟩
    · exact ⟨[.tr3, .cx01, .cx10, .cx12, .cx21, .cx23, .cx32, .cx03, .cx13], fun b => rfl⟩
    · exact ⟨[.tr1, .tr3, .cx01, .cx10, .cx12, .cx21, .cx23, .cx32, .cx13], fun b => rfl⟩
    · exact ⟨[.tr2, .tr3, .cx01, .cx10, .cx12, .cx21, .cx23, .cx32, .cx03], fun b => rfl⟩
    · exact ⟨[.tr1, .tr2, .tr3, .cx01, .cx10, .cx12, .cx21, .cx23, .cx32], fun b => rfl⟩
  · change Hall [0, 2, 4, 6, 9, 11, 13, 15] _
    refine consH ?_ (consH ?_ (consH ?_ (consH ?_ (consH ?_ (consH ?_ (consH ?_ (consH ?_ (nilH))))))))
    · exact ⟨[.cx01, .cx10, .cx12, .cx21, .cx02, .cx12, .cx32, .cx23], fun b => rfl⟩
    · exact ⟨[.tr1, .cx01, .cx10, .cx12, .cx21, .cx02, .cx12, .cx32, .cx03, .cx23], fun b => rfl⟩
    · exact ⟨[.tr2, .cx01, .cx10, .cx12, .cx21, .cx02, .cx12, .cx32, .cx13, .cx23], fun b => rfl⟩
    · exact ⟨[.tr1, .tr2, .cx01, .cx10, .cx12, .cx21, .cx02, .cx12, .cx32, .cx03, .cx13, .cx23], fun b => rfl⟩
    · exact ⟨[.tr0, .tr3, .cx01, .cx10, .cx12, .cx21, .cx02, .cx12, .cx32], fun b => rfl⟩
    · exact ⟨[.tr0, .tr1, .tr3, .cx01, .cx10, .cx12, .cx21, .cx02, .cx12, .cx32, .cx03], fun b => rfl⟩
    · exact ⟨[.tr0, .tr2, .tr3, .cx01, .cx10, .cx12, .cx21, .cx02, .cx12, .cx32, .cx13], fun b => rfl⟩
    · exact ⟨[.tr0, .tr1, .tr2, .tr3, .cx01, .cx10, .cx12, .cx21, .cx02, .cx12, .cx32, .cx03, .cx13], fun b => rfl⟩
  · change Hall [0, 2, 5, 7, 8, 10, 13, 15] _
    refine consH ?_ (consH ?_ (consH ?_ (consH ?_ (consH ?_ (consH ?_ (consH ?_ (consH ?_ (nilH))))))))
    · exact ⟨[.cx01, .cx10, .cx01, .cx21, .cx23, .cx32, .cx13, .cx23], fun b => rfl⟩
    · exact ⟨[.tr1, .cx01, .cx10, .cx01, .cx21, .cx23, .cx32, .cx03, .cx13, .cx23], fun b => rfl⟩
    · exact ⟨[.tr0, .tr2, .cx01, .cx10, .cx01, .cx21, .cx23, .cx32, .cx23], fun b => rfl⟩
    · exact ⟨[.tr0, .tr1, .tr2, .cx01, .cx10, .cx01, .cx21, .cx23, .cx32, .cx03, .cx23], fun b => rfl⟩
    · exact ⟨[.tr3, .cx01, .cx10, .cx01, .cx21, .cx23, .cx32, .cx13], fun b => rfl⟩
    · exact ⟨[.tr1, .tr3, .cx01, .cx10, .cx01, .cx21, .cx23, .cx32, .cx03, .cx13], fun b => rfl⟩
    · exact ⟨[.tr0, .tr2, .tr3, .cx01, .cx10, .cx01, .cx21, .cx23, .cx32], fun b => rfl⟩
    · exact ⟨[.tr0, .tr1, .tr2, .tr3, .cx01, .cx10, .cx01, .cx21, .cx23, .cx32, .cx03], fun b => rfl⟩
  · change Hall [0, 2, 5, 7, 9, 11, 12, 14] _
    refine consH ?_ (consH ?_ (consH ?_ (consH ?_ (consH ?_ (consH ?_ (consH ?_ (consH ?_ (nilH))))))))
    · exact ⟨[.cx01, .cx10, .cx01, .cx21, .cx12, .cx32, .cx23], fun b => rfl⟩
    · exact ⟨[.tr1, .cx01, .cx10, .cx01, .cx21, .cx12, .cx32, .cx03, .cx23], fun b => rfl⟩
    · exact ⟨[.tr0, .tr2, .cx01, .cx10, .cx01, .cx21, .cx12, .cx32, .cx13, .cx23], fun b => rfl⟩
    · exact ⟨[.tr0, .tr1, .tr2, .cx01, .cx10, .cx01, .cx21, .cx12, .cx32, .cx03, .cx13, .cx23], fun b => rfl⟩
    · exact ⟨[.tr0, .tr3, .cx01, .cx10, .cx01, .cx21, .cx12, .cx32], fun b => rfl⟩
    · exact ⟨[.tr0, .tr1, .tr3, .cx01, .cx10, .cx01, .cx21, .cx12, .cx32, .cx03], fun b => rfl⟩
    · exact ⟨[.tr2, .tr3, .cx01, .cx10, .cx01, .cx21, .cx12, .cx32, .cx13], fun b => rfl⟩
    · exact ⟨[.tr1, .tr2, .tr3, .cx01, .cx10, .cx01, .cx21, .cx12, .cx32, .cx03, .cx13], fun b => rfl⟩
  · change Hall [0, 3, 4, 7, 8, 11, 12, 15] _
    refine consH ?_ (consH ?_ (consH ?_ (consH ?_ (consH ?_ (consH ?_ (consH ?_ (consH ?_ (nilH))))))))
    · exact ⟨[.cx10, .cx12, .cx21, .cx23, .cx32, .cx03, .cx13, .cx23], fun b => rfl⟩
    · exact ⟨[.tr0, .tr1, .cx10, .cx12, .cx21, .cx23, .cx32, .cx13, .cx23], fun b => rfl⟩
    · exact ⟨[.tr2, .cx10, .cx12, .cx21, .cx23, .cx32, .cx03, .cx23], fun b => rfl⟩
    · exact ⟨[.tr0, .tr1, .tr2, .cx10, .cx12, .cx21, .cx23, .cx32, .cx23], fun b => rfl⟩
    · exact ⟨[.tr3, .cx10, .cx12, .cx21, .cx23, .cx32, .cx03, .cx13], fun b => rfl⟩
    · exact ⟨[.tr0, .tr1, .tr3, .cx10, .cx12, .cx21, .cx23, .cx32, .cx13], fun b => rfl⟩
    · exact ⟨[.tr2, .tr3, .cx10, .cx12, .cx21, .cx23, .cx32, .cx03], fun b => rfl⟩
    · exact ⟨[.tr0, .tr1, .tr2, .tr3, .cx10, .cx12, .cx21, .cx23, .cx32], fun b => rfl⟩
  · change Hall [0, 3, 4, 7, 9, 10, 13, 14] _
    refine consH ?_ (consH ?_ (consH ?_ (consH ?_ (consH ?_ (consH ?_ (consH ?_ (consH ?_ (nilH))))))))
    · exact ⟨[.cx10, .cx12, .cx21, .cx02, .cx12, .cx32, .cx23], fun b => rfl⟩
    · exact ⟨[.tr0, .tr1, .cx10, .cx12, .cx21, .cx02, .cx12, .cx32, .cx03, .cx23], fun b => rfl⟩
    · exact ⟨[.tr2, .cx10, .cx12, .cx21, .cx02, .cx12, .cx32, .cx13, .cx23], fun b => rfl⟩
    · exact ⟨[.tr0, .tr1, .tr2, .cx10, .cx12, .cx21, .cx02, .cx12, .cx32, .cx03, .cx13, .cx23], fun b => rfl⟩
    · exact ⟨[.tr0, .tr3, .cx10, .cx12, .cx21, .cx02, .cx12, .cx32], fun b => rfl⟩
    · exact ⟨[.tr1, .tr3, .cx10, .cx12, .cx21, .cx02, .cx12, .cx32, .cx03], fun b => rfl⟩
    · exact ⟨[.tr0, .tr2, .tr3, .cx10, .cx12, .cx21, .cx02, .cx12, .cx32, .cx13], fun b => rfl⟩
    · exact ⟨[.tr1, .tr2, .tr3, .cx10, .cx12, .cx21, .cx02, .cx12, .cx32, .cx03, .cx13], fun b => rfl⟩
  · change Hall [0, 3, 5, 6, 8, 11, 13, 14] _
    refine consH ?_ (consH ?_ (consH ?_ (consH ?_ (consH ?_ (consH ?_ (consH ?_ (consH ?_ (nilH))))))))
    · exact ⟨[.cx10, .cx01, .cx21, .cx23, .cx32, .cx13, .cx23], fun b => rfl⟩
    · exact ⟨[.tr0, .tr1, .cx10, .cx01, .cx21, .cx23, .cx32, .cx03, .cx13, .cx23], fun b => rfl⟩
    · exact ⟨[.tr0, .tr2, .cx10, .cx01, .cx21, .cx23, .cx32, .cx23], fun b => rfl⟩
    · exact ⟨[.tr1, .tr2, .cx10, .cx01, .cx21, .cx23, .cx32, .cx03, .cx23], fun b => rfl⟩
    · exact ⟨[.tr3, .cx10, .cx01, .cx21, .cx23, .cx32, .cx13], fun b => rfl⟩
    · exact ⟨[.tr0, .tr1, .tr3, .cx10, .cx01, .cx21, .cx23, .cx32, .cx03, .cx13], fun b => rfl⟩
    · exact ⟨[.tr0, .tr2, .tr3, .cx10, .cx01, .cx21, .cx23, .cx32], fun b => rfl⟩
    · exact ⟨[.tr1, .tr2, .tr3, .cx10, .cx01, .cx21, .cx23, .cx32, .cx03], fun b => rfl⟩
  · change Hall [0, 3, 5, 6, 9, 10, 12, 15] _
    refine consH ?_ (consH ?_ (consH ?_ (consH ?_ (consH ?_ (consH ?_ (consH ?_ (consH ?_ (nilH))))))))
    · exact ⟨[.cx10, .cx01, .cx21, .cx12, .cx32, .cx23], fun b => rfl⟩
    · exact ⟨[.tr0, .tr1, .cx10, .cx01, .cx21, .cx12, .cx32, .cx03, .cx23], fun b => rfl⟩
    · exact ⟨[.tr0, .tr2, .cx10, .cx01, .cx21, .cx12, .cx32, .cx13, .cx23], fun b => rfl⟩
    · exact ⟨[.tr1, .tr2, .cx10, .cx01, .cx21, .cx12, .cx32, .cx03, .cx13, .cx23], fun b => rfl⟩
    · exact ⟨[.tr0, .tr3, .cx10, .cx01, .cx21, .cx12, .cx32], fun b => rfl⟩
    · exact ⟨[.tr1, .tr3, .cx10, .cx01, .cx21, .cx12, .cx32, .cx03], fun b => rfl⟩
    · exact ⟨[.tr2, .tr3, .cx10, .cx01, .cx21, .cx12, .cx32, .cx13], fun b => rfl⟩
    · exact ⟨[.tr0, .tr1, .tr2, .tr3, .cx10, .cx01, .cx21, .cx12, .cx32, .cx03, .cx13], fun b => rfl⟩
  · change Hall [8, 9, 10, 11, 12, 13, 14, 15] _
    refine consH ?_ (consH ?_ (consH ?_ (consH ?_ (consH ?_ (consH ?_ (consH ?_ (consH ?_ (nilH))))))))
    · exact ⟨[.tr3], fun b => rfl⟩
    · exact ⟨[.tr0, .tr3, .cx03], fun b => rfl⟩
    · exact ⟨[.tr1, .tr3, .cx13], fun b => rfl⟩
    · exact ⟨[.tr0, .tr1, .tr3, .cx03, .cx13], fun b => rfl⟩
    · exact ⟨[.tr2, .tr3, .cx23], fun b => rfl⟩
    · exact ⟨[.tr0, .tr2, .tr3, .cx03, .cx23], fun b => rfl⟩
    · exact ⟨[.tr1, .tr2, .tr3, .cx13, .cx23], fun b => rfl⟩
    · exact ⟨[.tr0, .tr1, .tr2, .tr3, .cx03, .cx13, .cx23], fun b => rfl⟩
  · change Hall [4, 5, 6, 7, 12, 13, 14, 15] _
    refine consH ?_ (consH ?_ (consH ?_ (consH ?_ (consH ?_ (consH ?_ (consH ?_ (consH ?_ (nilH))))))))
    · exact ⟨[.tr2, .cx23, .cx32, .cx23], fun b => rfl⟩
    · exact ⟨[.tr0, .tr2, .cx23, .cx32, .cx03, .cx23], fun b => rfl⟩
    · exact ⟨[.tr1, .tr2, .cx23, .cx32, .cx13, .cx23], fun b => rfl⟩
    · exact ⟨[.tr0, .tr1, .tr2, .cx23, .cx32, .cx03, .cx13, .cx23], fun b => rfl⟩
    · exact ⟨[.tr2, .tr3, .cx23, .cx32], fun b => rfl⟩
    · exact ⟨[.tr0, .tr2, .tr3, .cx23, .cx32, .cx03], fun b => rfl⟩
    · exact ⟨[.tr1, .tr2, .tr3, .cx23, .cx32, .cx13], fun b => rfl⟩
    · exact ⟨[.tr0, .tr1, .tr2, .tr3, .cx23, .cx32, .cx03, .cx13], fun b => rfl⟩
  · change Hall [4, 5, 6, 7, 8, 9, 10, 11] _
    refine consH ?_ (consH ?_ (consH ?_ (consH ?_ (consH ?_ (consH ?_ (consH ?_ (consH ?_ (nilH))))))))
    · exact ⟨[.tr2, .cx32, .cx23], fun b => rfl⟩
    · exact ⟨[.tr0, .tr2, .cx32, .cx03, .cx23], fun b => rfl⟩
    · exact ⟨[.tr1, .tr2, .cx32, .cx13, .cx23], fun b => rfl⟩
    · exact ⟨[.tr0, .tr1, .tr2, .cx32, .cx03, .cx13, .cx23], fun b => rfl⟩
    · exact ⟨[.tr3, .cx32], fun b => rfl⟩
    · exact ⟨[.tr0, .tr3, .cx32, .cx03], fun b => rfl⟩
    · exact ⟨[.tr1, .tr3, .cx32, .cx13], fun b => rfl⟩
    · exact ⟨[.tr0, .tr1, .tr3, .cx32, .cx03, .cx13], fun b => rfl⟩
  · change Hall [2, 3, 6, 7, 10, 11, 14, 15] _
    refine consH ?_ (consH ?_ (consH ?_ (consH ?_ (consH ?_ (consH ?_ (consH ?_ (consH ?_ (nilH))))))))
    · exact ⟨[.tr1, .cx12, .cx21, .cx23, .cx32, .cx13, .cx23], fun b => rfl⟩
    · exact ⟨[.tr0, .tr1, .cx12, .cx21, .cx23, .cx32, .cx03, .cx13, .cx23], fun b => rfl⟩
    · exact ⟨[.tr1, .tr2, .cx12, .cx21, .cx23, .cx32, .cx23], fun b => rfl⟩
    · exact ⟨[.tr0, .tr1, .tr2, .cx12, .cx21, .cx23, .cx32, .cx03, .cx23], fun b => rfl⟩
    · exact ⟨[.tr1, .tr3, .cx12, .cx21, .cx23, .cx32, .cx13], fun b => rfl⟩
    · exact ⟨[.tr0, .tr1, .tr3, .cx12, .cx21, .cx23, .cx32, .cx03, .cx13], fun b => rfl⟩
    · exact ⟨[.tr1, .tr2, .tr3, .cx12, .cx21, .cx23, .cx32], fun b => rfl⟩
    · exact ⟨[.tr0, .tr1, .tr2, .tr3, .cx12, .cx21, .cx23, .cx32, .cx03], fun b => rfl⟩
  · change Hall [2, 3, 6, 7, 8, 9, 12, 13] _
    refine consH ?_ (consH ?_ (consH ?_ (consH ?_ (consH ?_ (consH ?_ (consH ?_ (consH ?_ (nilH))))))))
    · exact ⟨[.tr1, .cx12, .cx21, .cx12, .cx32, .cx23], fun b => rfl⟩
    · exact ⟨[.tr0, .tr1, .cx12, .cx21, .cx12, .cx32, .cx03, .cx23], fun b => rfl⟩
    · exact ⟨[.tr1, .tr2, .cx12, .cx21, .cx12, .cx32, .cx13, .cx23], fun b => rfl⟩
    · exact ⟨[.tr0, .tr1, .tr2, .cx12, .cx21, .cx12, .cx32, .cx03, .cx13, .cx23], fun b => rfl⟩
    · exact ⟨[.tr3, .cx12, .cx21, .cx12, .cx32], fun b => rfl⟩
    · exact ⟨[.tr0, .tr3, .cx12, .cx21, .cx12, .cx32, .cx03], fun b => rfl⟩
    · exact ⟨[.tr2, .tr3, .cx12, .cx21, .cx12, .cx32, .cx13], fun b => rfl⟩
    · exact ⟨[.tr0, .tr2, .tr3, .cx12, .cx21, .cx12, .cx32, .cx03, .cx13], fun b => rfl⟩
  · change Hall [2, 3, 4, 5, 10, 11, 12, 13] _
    refine consH ?_ (consH ?_ (consH ?_ (consH ?_ (consH ?_ (consH ?_ (consH ?_ (consH ?_ (nilH))))))))
    · exact ⟨[.tr1, .cx21, .cx23, .cx32, .cx13, .cx23], fun b => rfl⟩
    · exact ⟨[.tr0, .tr1, .cx21, .cx23, .cx32, .cx03, .cx13, .cx23], fun b => rfl⟩
    · exact ⟨[.tr2, .cx21, .cx23, .cx32, .cx23], fun b => rfl⟩
    · exact ⟨[.tr0, .tr2, .cx21, .cx23, .cx32, .cx03, .cx23], fun b => rfl⟩
    · exact ⟨[.tr1, .tr3, .cx21, .cx23, .cx32, .cx13], fun b => rfl⟩
    · exact ⟨[.tr0, .tr1, .tr3, .cx21, .cx23, .cx32, .cx03, .cx13], fun b => rfl⟩
    · exact ⟨[.tr2, .tr3, .cx21, .cx23, .cx32], fun b => rfl⟩
    · exact ⟨[.tr0, .tr2, .tr3, .cx21, .cx23, .cx32, .cx03], fun b => rfl⟩
  · change Hall [2, 3, 4, 5, 8, 9, 14, 15] _
    refine consH ?_ (consH ?_ (consH ?_ (consH ?_ (consH ?_ (consH ?_ (consH ?_ (consH ?_ (nilH))))))))
    · exact ⟨[.tr1, .cx21, .cx12, .cx32, .cx23], fun b => rfl⟩
    · exact ⟨[.tr0, .tr1, .cx21, .cx12, .cx32, .cx03, .cx23], fun b => rfl⟩
    · exact ⟨[.tr2, .cx21, .cx12, .cx32, .cx13, .cx23], fun b => rfl⟩
    · exact ⟨[.tr0, .tr2, .cx21, .cx12, .cx32, .cx03, .cx13, .cx23], fun b => rfl⟩
    · exact ⟨[.tr3, .cx21, .cx12, .cx32], fun b => rfl⟩
    · exact ⟨[.tr0, .tr3, .cx21, .cx12, .cx32, .cx03], fun b => rfl⟩
    · exact ⟨[.tr1, .tr2, .tr3, .cx21, .cx12, .cx32, .cx13], fun b => rfl⟩
    · exact ⟨[.tr0, .tr1, .tr2, .tr3, .cx21, .cx12, .cx32, .cx03, .cx13], fun b => rfl⟩
  · change Hall [1, 3, 5, 7, 9, 11, 13, 15] _
    refine consH ?_ (consH ?_ (consH ?_ (consH ?_ (consH ?_ (consH ?_ (consH ?_ (consH ?_ (nilH))))))))
    · exact ⟨[.tr0, .cx01, .cx10, .cx12, .cx21, .cx23, .cx32, .cx03, .cx13, .cx23], fun b => rfl⟩
    · exact ⟨[.tr0, .tr1, .cx01, .cx10, .cx12, .cx21, .cx23, .cx32, .cx13, .cx23], fun b => rfl⟩
    · exact ⟨[.tr0, .tr2, .cx01, .cx10, .cx12, .cx21, .cx23, .cx32, .cx03, .cx23], fun b => rfl⟩
    · exact ⟨[.tr0, .tr1, .tr2, .cx01, .cx10, .cx12, .cx21, .cx23, .cx32, .cx23], fun b => rfl⟩
    · exact ⟨[.tr0, .tr3, .cx01, .cx10, .cx12, .cx21, .cx23, .cx32, .cx03, .cx13], fun b => rfl⟩
    · exact ⟨[.tr0, .tr1, .tr3, .cx01, .cx10, .cx12, .cx21, .cx23, .cx32, .cx13], fun b => rfl⟩
    · exact ⟨[.tr0, .tr2, .tr3, .cx01, .cx10, .cx12, .cx21, .cx23, .cx32, .cx03], fun b => rfl⟩
    · exact ⟨[.tr0, .tr1, .tr2, .tr3, .cx01, .cx10, .cx12, .cx21, .cx23, .cx32], fun b => rfl⟩
  · change Hall [1, 3, 5, 7, 8, 10, 12, 14] _
    refine consH ?_ (consH ?_ (consH ?_ (consH ?_ (consH ?_ (consH ?_ (consH ?_ (consH ?_ (nilH))))))))
    · exact ⟨[.tr0, .cx01, .cx10, .cx12, .cx21, .cx02, .cx12, .cx32, .cx23], fun b => rfl⟩
    · exact ⟨[.tr0, .tr1, .cx01, .cx10, .cx12, .cx21, .cx02, .cx12, .cx32, .cx03, .cx23], fun b => rfl⟩
    · exact ⟨[.tr0, .tr2, .cx01, .cx10, .cx12, .cx21, .cx02, .cx12, .cx32, .cx13, .cx23], fun b => rfl⟩
    · exact ⟨[.tr0, .tr1, .tr2, .cx01, .cx10, .cx12, .cx21, .cx02, .cx12, .cx32, .cx03, .cx13, .cx23], fun b => rfl⟩
    · exact ⟨[.tr3, .cx01, .cx10, .cx12, .cx21, .cx02, .cx12, .cx32], fun b => rfl⟩
    · exact ⟨[.tr1, .tr3, .cx01, .cx10, .cx12, .cx21, .cx02, .cx12, .cx32, .cx03], fun b => rfl⟩
    · exact ⟨[.tr2, .tr3, .cx01, .cx10, .cx12, .cx21, .cx02, .cx12, .cx32, .cx13], fun b => rfl⟩
    · exact ⟨[.tr1, .tr2, .tr3, .cx01, .cx10, .cx12, .cx21, .cx02, .cx12, .cx32, .cx03, .cx13], fun b => rfl⟩
  · change Hall [1, 3, 4, 6, 9, 11, 12, 14] _
    refine consH ?_ (consH ?_ (consH ?_ (consH ?_ (consH ?_ (consH ?_ (consH ?_ (consH ?_ (nilH))))))))
    · exact ⟨[.tr0, .cx01, .cx10, .cx01, .cx21, .cx23, .cx32, .cx13, .cx23], fun b => rfl⟩
    · exact ⟨[.tr0, .tr1, .cx01, .cx10, .cx01, .cx21, .cx23, .cx32, .cx03, .cx13, .cx23], fun b => rfl⟩
    · exact ⟨[.tr2, .cx01, .cx10, .cx01, .cx21, .cx23, .cx32, .cx23], fun b => rfl⟩
    · exact ⟨[.tr1, .tr2, .cx01, .cx10, .cx01, .cx21, .cx23, .cx32, .cx03, .cx23], fun b => rfl⟩
    · exact ⟨[.tr0, .tr3, .cx01, .cx10, .cx01, .cx21, .cx23, .cx32, .cx13], fun b => rfl⟩
    · exact ⟨[.tr0, .tr1, .tr3, .cx01, .cx10, .cx01, .cx21, .cx23, .cx32, .cx03, .cx13], fun b => rfl⟩
    · exact ⟨[.tr2, .tr3, .cx01, .cx10, .cx01, .cx21, .cx23, .cx32], fun b => rfl⟩
    · exact ⟨[.tr1, .tr2, .tr3, .cx01, .cx10, .cx01, .cx21, .cx23, .cx32, .cx03], fun b => rfl⟩
  · change Hall [1, 3, 4, 6, 8, 10, 13, 15] _
    refine consH ?_ (consH ?_ (consH ?_ (consH ?_ (consH ?_ (consH ?_ (consH ?_ (consH ?_ (nilH))))))))
    · exact ⟨[.tr0, .cx01, .cx10, .cx01, .cx21, .cx12, .cx32, .cx23], fun b => rfl⟩
    · exact ⟨[.tr0, .tr1, .cx01, .cx10, .cx01, .cx21, .cx12, .cx32, .cx03, .cx23], fun b => rfl⟩
    · exact ⟨[.tr2, .cx01, .cx10, .cx01, .cx21, .cx12, .cx32, .cx13, .cx23], fun b => rfl⟩
    · exact ⟨[.tr1, .tr2, .cx01, .cx10, .cx01, .cx21, .cx12, .cx32, .cx03, .cx13, .cx23], fun b => rfl⟩
    · exact ⟨[.tr3, .cx01, .cx10, .cx01, .cx21, .cx12, .cx32], fun b => rfl⟩
    · exact ⟨[.tr1, .tr3, .cx01, .cx10, .cx01, .cx21, .cx12, .cx32, .cx03], fun b => rfl⟩
    · exact ⟨[.tr0, .tr2, .tr3, .cx01, .cx10, .cx01, .cx21, .cx12, .cx32, .cx13], fun b => rfl⟩
    · exact ⟨[.tr0, .tr1, .tr2, .tr3, .cx01, .cx10, .cx01, .cx21, .cx12, .cx32, .cx03, .cx13], fun b => rfl⟩
  · change Hall [1, 2, 5, 6, 9, 10, 13, 14] _
    refine consH ?_ (consH ?_ (consH ?_ (consH ?_ (consH ?_ (consH ?_ (consH ?_ (consH ?_ (nilH))))))))
    · exact ⟨[.tr0, .cx10, .cx12, .cx21, .cx23, .cx32, .cx03, .cx13, .cx23], fun b => rfl⟩
    · exact ⟨[.tr1, .cx10, .cx12, .cx21, .cx23, .cx32, .cx13, .cx23], fun b => rfl⟩
    · exact ⟨[.tr0, .tr2, .cx10, .cx12, .cx21, .cx23, .cx32, .cx03, .cx23], fun b => rfl⟩
    · exact ⟨[.tr1, .tr2, .cx10, .cx12, .cx21, .cx23, .cx32, .cx23], fun b => rfl⟩
    · exact ⟨[.tr0, .tr3, .cx10, .cx12, .cx21, .cx23, .cx32, .cx03, .cx13], fun b => rfl⟩
    · exact ⟨[.tr1, .tr3, .cx10, .cx12, .cx21, .cx23, .cx32, .cx13], fun b => rfl⟩
    · exact ⟨[.tr0, .tr2, .tr3, .cx10, .cx12, .cx21, .cx23, .cx32, .cx03], fun b => rfl⟩
    · exact ⟨[.tr1, .tr2, .tr3, .cx10, .cx12, .cx21, .cx23, .cx32], fun b => rfl⟩
  · change Hall [1, 2, 5, 6, 8, 11, 12, 15] _
    refine consH ?_ (consH ?_ (consH ?_ (consH ?_ (consH ?_ (consH ?_ (consH ?_ (consH ?_ (nilH))))))))
    · exact ⟨[.tr0, .cx10, .cx12, .cx21, .cx02, .cx12, .cx32, .cx23], fun b => rfl⟩
    · exact ⟨[.tr1, .cx10, .cx12, .cx21, .cx02, .cx12, .cx32, .cx03, .cx23], fun b => rfl⟩
    · exact ⟨[.tr0, .tr2, .cx10, .cx12, .cx21, .cx02, .cx12, .cx32, .cx13, .cx23], fun b => rfl⟩
    · exact ⟨[.tr1, .tr2, .cx10, .cx12, .cx21, .cx02, .cx12, .cx32, .cx03, .cx13, .cx23], fun b => rfl⟩
    · exact ⟨[.tr3, .cx10, .cx12, .cx21, .cx02, .cx12, .cx32], fun b => rfl⟩
    · exact ⟨[.tr0, .tr1, .tr3, .cx10, .cx12, .cx21, .cx02, .cx12, .cx32, .cx03], fun b => rfl⟩
    · exact ⟨[.tr2, .tr3, .cx10, .cx12, .cx21, .cx02, .cx12, .cx32, .cx13], fun b => rfl⟩
    · exact ⟨[.tr0, .tr1, .tr2, .tr3, .cx10, .cx12, .cx21, .cx02, .cx12, .cx32, .cx03, .cx13], fun b => rfl⟩
  · change Hall [1, 2, 4, 7, 9, 10, 12, 15] _
    refine consH ?_ (consH ?_ (consH ?_ (consH ?_ (consH ?_ (consH ?_ (consH ?_ (consH ?_ (nilH))))))))
    · exact ⟨[.tr0, .cx10, .cx01, .cx21, .cx23, .cx32, .cx13, .cx23], fun b => rfl⟩
    · exact ⟨[.tr1, .cx10, .cx01, .cx21, .cx23, .cx32, .cx03, .cx13, .cx23], fun b => rfl⟩
    · exact ⟨[.tr2, .cx10, .cx01, .cx21, .cx23, .cx32, .cx23], fun b => rfl⟩
    · exact ⟨[.tr0, .tr1, .tr2, .cx10, .cx01, .cx21, .cx23, .cx32, .cx03, .cx23], fun b => rfl⟩
    · exact ⟨[.tr0, .tr3, .cx10, .cx01, .cx21, .cx23, .cx32, .cx13], fun b => rfl⟩
    · exact ⟨[.tr1, .tr3, .cx10, .cx01, .cx21, .cx23, .cx32, .cx03, .cx13], fun b => rfl⟩
    · exact ⟨[.tr2, .tr3, .cx10, .cx01, .cx21, .cx23, .cx32], fun b => rfl⟩
    · exact ⟨[.tr0, .tr1, .tr2, .tr3, .cx10, .cx01, .cx21, .cx23, .cx32, .cx03], fun b => rfl⟩
  · change Hall [1, 2, 4, 7, 8, 11, 13, 14] _
    refine consH ?_ (consH ?_ (consH ?_ (consH ?_ (consH ?_ (consH ?_ (consH ?_ (consH ?_ (nilH))))))))
    · exact ⟨[.tr0, .cx10, .cx01, .cx21, .cx12, .cx32, .cx23], fun b => rfl⟩
    · exact ⟨[.tr1, .cx10, .cx01, .cx21, .cx12, .cx32, .cx03, .cx23], fun b => rfl⟩
    · exact ⟨[.tr2, .cx10, .cx01, .cx21, .cx12, .cx32, .cx13, .cx23], fun b => rfl⟩
    · exact ⟨[.tr0, .tr1, .tr2, .cx10, .cx01, .cx21, .cx12, .cx32, .cx03, .cx13, .cx23], fun b => rfl⟩
    · exact ⟨[.tr3, .cx10, .cx01, .cx21, .cx12, .cx32], fun b => rfl⟩
    · exact ⟨[.tr0, .tr1, .tr3, .cx10, .cx01, .cx21, .cx12, .cx32, .cx03], fun b => rfl⟩
    · exact ⟨[.tr0, .tr2, .tr3, .cx10, .cx01, .cx21, .cx12, .cx32, .cx13], fun b => rfl⟩
    · exact ⟨[.tr1, .tr2, .tr3, .cx10, .cx01, .cx21, .cx12, .cx32, .cx03, .cx13], fun b => rfl⟩

end BW16Half2
