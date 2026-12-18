import Stage_obfuscate
import LHColumn2

/-! Generated missing key-only hash column lanes and sums. -/
set_option autoImplicit false
set_option maxHeartbeats 4000000
set_option maxRecDepth 16384
set_option linter.unusedVariables false
namespace Stage_obfuscate
local notation "mxxNat0" => 1809251394327365744250316798798350396453362684746139641520435240552807944993
local notation "mxxNat1" => 904625697163682872125158399399175198226681342373069820760217620276403972497
local notation "mxxNat2" => 1356938545745524308187737599098762797340022013559604731140326430414605958745
local notation "mxxNat3" => 1583094970036445026219027198948556596896692349152872186330380835483706951869
local notation "mxxNat4" => 113107624228963781594181033493101362863303517002274961336238933002853352749086
local notation "mxxNat5" => 69651077346313943864396058020757492305254423511695592355057284522313460167605
local notation "mxxNat6" => 863935873156883483801380117968366215126379110035682292552423746066406578471
local notation "mxxNat7" => 1224430409422355437355602951403039070751149016291967033667224370016023747552
local notation "mxxNat8" => 1577331461107503857687361648278377550964861539914994428956938744873164216254
local notation "mxxNat9" => 231620637999516441280060882203998849893024391639068770271694775176939662912
local notation "mxxNat10" => 286408645742909803465705372805876867840931182364166978575391001671831167302
local notation "mxxNat11" => 298711634382445948711902742905408453456759239282082071569621589367657095967
local notation "mxxNat12" => 219089036031829445592811799854487743320524387605977847215365204910691587089
local notation "mxxMat0" => Mxx.Primitives.ExactMatrix modulus_0 8 2 54
local notation "mxxMat1" => Mxx.Primitives.ExactMatrix modulus_0 8 1 25
local notation "mxxMat2" => Mxx.Primitives.ExactMatrix modulus_0 8 1 50
local notation "mxxMat3" => Mxx.Primitives.ExactMatrix modulus_0 8 1 1
local notation "mxxMat4" => Mxx.Primitives.ExactMatrix modulus_0 8 25 1
local notation "mxxMat5" => Mxx.Primitives.ExactMatrix modulus_0 8 1 2
local notation "mxxMat6" => Mxx.Primitives.ExactMatrix modulus_0 8 1 54
local notation "mxxMat7" => Mxx.Primitives.ExactMatrix modulus_0 8 54 1
local notation "mxxMat8" => Mxx.Primitives.ExactMatrix modulus_0 8 2 1
local notation "mxxMat9" => Mxx.Primitives.ExactMatrix modulus_0 8 2 25
local notation "mxxMat10" => Mxx.Primitives.ExactMatrix modulus_0 8 50 1
local notation "mxxMat11" => Mxx.Primitives.ExactMatrix modulus_0 8 25 25
/-- The column-action lane `scope_483`. -/
theorem scope_483.lane {backend : MxxRuntime.BackendContext} {model : MxxRuntime.HashModel} {params : Params} {x_3 : Nat} {x_4 : Nat} {i_2 : Nat} {inputs : mxxMat1 × mxxMat1 × mxxMat1 × mxxMat1 × mxxMat1 × mxxMat1 × mxxMat1 × mxxMat1 × Unit} {outputs : mxxMat2 × mxxMat2 × Unit} {L : MxxRuntime.RegularLayout modulus_0}
    (hL : backend.regularLayout modulus_0 8 = some L) (hm : 1 * L.digitCount = 25)
    (h : scope_483 backend model params x_3 x_4 i_2 inputs outputs) :
    ∀ t : Fin 2, RefreshTopProof.Gen.castRow
        (![outputs.1, outputs.2.1] t : Mxx.Primitives.ExactMatrix modulus_0 8 (1 * 1) ((25 + 25) * 1)) =
      RefreshTopProof.Gen.placeCol (25 + 25) i_2
        (LHProof.laneAt (LHProof.decOf L hm) (![inputs.1, inputs.2.2.2.2.2.2.1] t) (![inputs.2.2.2.1, inputs.2.2.2.2.2.2.2.1] t)
          ![inputs.2.1, inputs.2.2.1] ![inputs.2.2.2.2.1, inputs.2.2.2.2.2.1] i_2) := by
  obtain ⟨w_4_0, w_6_0, w_7_0, w_8_0, w_9_0, w_13_0, w_15_0, w_16_0, w_17_0, w_18_0, w_21_0, w_27_0, hc0, hc1⟩ := h

  have hj : i_2 < 25 + 25 := by
    have := hc0.2.1
    simp only [Int.ofNat_eq_natCast] at this
    omega
  have hout := hc1.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  subst hout
  exact LHProof.lane2' (q := modulus_0) (n := 8) (m := 25) (c := 25) (by norm_num) hL hm
    (by norm_num) (by norm_num [modulus_0]) hj hc0.2.2.2.2.2.2.2.2.2.2.2.1 hc0.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1 hc0.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1 hc0.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1 hc0.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1 hc1.2.2.2.1 hc1.2.2.2.2.2.2.2.2.2.2.2.2.1 hc1.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1 hc1.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1 hc1.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
    (fun t ↦ by fin_cases t <;> first | exact hc1.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1 | exact hc1.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1)
/-- The column-action lane `scope_484`. -/
theorem scope_484.lane {backend : MxxRuntime.BackendContext} {model : MxxRuntime.HashModel} {params : Params} {x_3 : Nat} {x_4 : Nat} {i_2 : Nat} {inputs : mxxMat1 × mxxMat1 × mxxMat1 × mxxMat1 × mxxMat1 × mxxMat1 × mxxMat1 × mxxMat1 × Unit} {outputs : mxxMat2 × mxxMat2 × Unit} {L : MxxRuntime.RegularLayout modulus_0}
    (hL : backend.regularLayout modulus_0 8 = some L) (hm : 1 * L.digitCount = 25)
    (h : scope_484 backend model params x_3 x_4 i_2 inputs outputs) :
    ∀ t : Fin 2, RefreshTopProof.Gen.castRow
        (![outputs.1, outputs.2.1] t : Mxx.Primitives.ExactMatrix modulus_0 8 (1 * 1) ((25 + 25) * 1)) =
      RefreshTopProof.Gen.placeCol (25 + 25) i_2
        (LHProof.laneAt (LHProof.decOf L hm) (![inputs.1, inputs.2.2.2.2.2.2.1] t) (![inputs.2.2.2.1, inputs.2.2.2.2.2.2.2.1] t)
          ![inputs.2.1, inputs.2.2.1] ![inputs.2.2.2.2.1, inputs.2.2.2.2.2.1] i_2) := by
  obtain ⟨w_4_0, w_6_0, w_7_0, w_8_0, w_9_0, w_13_0, w_15_0, w_16_0, w_17_0, w_18_0, w_21_0, w_27_0, hc0, hc1⟩ := h

  have hj : i_2 < 25 + 25 := by
    have := hc0.2.1
    simp only [Int.ofNat_eq_natCast] at this
    omega
  have hout := hc1.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  subst hout
  exact LHProof.lane2' (q := modulus_0) (n := 8) (m := 25) (c := 25) (by norm_num) hL hm
    (by norm_num) (by norm_num [modulus_0]) hj hc0.2.2.2.2.2.2.2.2.2.2.2.1 hc0.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1 hc0.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1 hc0.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1 hc0.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1 hc1.2.2.2.1 hc1.2.2.2.2.2.2.2.2.2.2.2.2.1 hc1.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1 hc1.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1 hc1.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
    (fun t ↦ by fin_cases t <;> first | exact hc1.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1 | exact hc1.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1)
/-- The column-action lane `scope_485`. -/
theorem scope_485.lane {backend : MxxRuntime.BackendContext} {model : MxxRuntime.HashModel} {params : Params} {x_3 : Nat} {x_4 : Nat} {i_2 : Nat} {inputs : mxxMat1 × mxxMat1 × mxxMat1 × mxxMat1 × mxxMat1 × mxxMat1 × mxxMat1 × mxxMat1 × Unit} {outputs : mxxMat2 × mxxMat2 × Unit} {L : MxxRuntime.RegularLayout modulus_0}
    (hL : backend.regularLayout modulus_0 8 = some L) (hm : 1 * L.digitCount = 25)
    (h : scope_485 backend model params x_3 x_4 i_2 inputs outputs) :
    ∀ t : Fin 2, RefreshTopProof.Gen.castRow
        (![outputs.1, outputs.2.1] t : Mxx.Primitives.ExactMatrix modulus_0 8 (1 * 1) ((25 + 25) * 1)) =
      RefreshTopProof.Gen.placeCol (25 + 25) i_2
        (LHProof.laneAt (LHProof.decOf L hm) (![inputs.1, inputs.2.2.2.2.2.2.1] t) (![inputs.2.2.2.1, inputs.2.2.2.2.2.2.2.1] t)
          ![inputs.2.1, inputs.2.2.1] ![inputs.2.2.2.2.1, inputs.2.2.2.2.2.1] i_2) := by
  obtain ⟨w_4_0, w_6_0, w_7_0, w_8_0, w_9_0, w_13_0, w_15_0, w_16_0, w_17_0, w_18_0, w_21_0, w_27_0, hc0, hc1⟩ := h

  have hj : i_2 < 25 + 25 := by
    have := hc0.2.1
    simp only [Int.ofNat_eq_natCast] at this
    omega
  have hout := hc1.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  subst hout
  exact LHProof.lane2' (q := modulus_0) (n := 8) (m := 25) (c := 25) (by norm_num) hL hm
    (by norm_num) (by norm_num [modulus_0]) hj hc0.2.2.2.2.2.2.2.2.2.2.2.1 hc0.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1 hc0.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1 hc0.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1 hc0.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1 hc1.2.2.2.1 hc1.2.2.2.2.2.2.2.2.2.2.2.2.1 hc1.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1 hc1.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1 hc1.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
    (fun t ↦ by fin_cases t <;> first | exact hc1.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1 | exact hc1.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1)
/-- The column-action lane `scope_486`. -/
theorem scope_486.lane {backend : MxxRuntime.BackendContext} {model : MxxRuntime.HashModel} {params : Params} {x_3 : Nat} {x_4 : Nat} {i_2 : Nat} {inputs : mxxMat1 × mxxMat1 × mxxMat1 × mxxMat1 × mxxMat1 × mxxMat1 × mxxMat1 × mxxMat1 × Unit} {outputs : mxxMat2 × mxxMat2 × Unit} {L : MxxRuntime.RegularLayout modulus_0}
    (hL : backend.regularLayout modulus_0 8 = some L) (hm : 1 * L.digitCount = 25)
    (h : scope_486 backend model params x_3 x_4 i_2 inputs outputs) :
    ∀ t : Fin 2, RefreshTopProof.Gen.castRow
        (![outputs.1, outputs.2.1] t : Mxx.Primitives.ExactMatrix modulus_0 8 (1 * 1) ((25 + 25) * 1)) =
      RefreshTopProof.Gen.placeCol (25 + 25) i_2
        (LHProof.laneAt (LHProof.decOf L hm) (![inputs.1, inputs.2.2.2.2.2.2.1] t) (![inputs.2.2.2.1, inputs.2.2.2.2.2.2.2.1] t)
          ![inputs.2.1, inputs.2.2.1] ![inputs.2.2.2.2.1, inputs.2.2.2.2.2.1] i_2) := by
  obtain ⟨w_4_0, w_6_0, w_7_0, w_8_0, w_9_0, w_13_0, w_15_0, w_16_0, w_17_0, w_18_0, w_21_0, w_27_0, hc0, hc1⟩ := h

  have hj : i_2 < 25 + 25 := by
    have := hc0.2.1
    simp only [Int.ofNat_eq_natCast] at this
    omega
  have hout := hc1.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  subst hout
  exact LHProof.lane2' (q := modulus_0) (n := 8) (m := 25) (c := 25) (by norm_num) hL hm
    (by norm_num) (by norm_num [modulus_0]) hj hc0.2.2.2.2.2.2.2.2.2.2.2.1 hc0.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1 hc0.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1 hc0.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1 hc0.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1 hc1.2.2.2.1 hc1.2.2.2.2.2.2.2.2.2.2.2.2.1 hc1.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1 hc1.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1 hc1.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
    (fun t ↦ by fin_cases t <;> first | exact hc1.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1 | exact hc1.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1)
/-- The column-action lane `scope_487`. -/
theorem scope_487.lane {backend : MxxRuntime.BackendContext} {model : MxxRuntime.HashModel} {params : Params} {x_3 : Nat} {x_4 : Nat} {i_2 : Nat} {inputs : mxxMat1 × mxxMat1 × mxxMat1 × mxxMat1 × mxxMat1 × mxxMat1 × mxxMat1 × mxxMat1 × Unit} {outputs : mxxMat2 × mxxMat2 × Unit} {L : MxxRuntime.RegularLayout modulus_0}
    (hL : backend.regularLayout modulus_0 8 = some L) (hm : 1 * L.digitCount = 25)
    (h : scope_487 backend model params x_3 x_4 i_2 inputs outputs) :
    ∀ t : Fin 2, RefreshTopProof.Gen.castRow
        (![outputs.1, outputs.2.1] t : Mxx.Primitives.ExactMatrix modulus_0 8 (1 * 1) ((25 + 25) * 1)) =
      RefreshTopProof.Gen.placeCol (25 + 25) i_2
        (LHProof.laneAt (LHProof.decOf L hm) (![inputs.1, inputs.2.2.2.2.2.2.1] t) (![inputs.2.2.2.1, inputs.2.2.2.2.2.2.2.1] t)
          ![inputs.2.1, inputs.2.2.1] ![inputs.2.2.2.2.1, inputs.2.2.2.2.2.1] i_2) := by
  obtain ⟨w_4_0, w_6_0, w_7_0, w_8_0, w_9_0, w_13_0, w_15_0, w_16_0, w_17_0, w_18_0, w_21_0, w_27_0, hc0, hc1⟩ := h

  have hj : i_2 < 25 + 25 := by
    have := hc0.2.1
    simp only [Int.ofNat_eq_natCast] at this
    omega
  have hout := hc1.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  subst hout
  exact LHProof.lane2' (q := modulus_0) (n := 8) (m := 25) (c := 25) (by norm_num) hL hm
    (by norm_num) (by norm_num [modulus_0]) hj hc0.2.2.2.2.2.2.2.2.2.2.2.1 hc0.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1 hc0.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1 hc0.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1 hc0.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1 hc1.2.2.2.1 hc1.2.2.2.2.2.2.2.2.2.2.2.2.1 hc1.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1 hc1.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1 hc1.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
    (fun t ↦ by fin_cases t <;> first | exact hc1.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1 | exact hc1.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1)
/-- The column-action lane `scope_488`. -/
theorem scope_488.lane {backend : MxxRuntime.BackendContext} {model : MxxRuntime.HashModel} {params : Params} {x_3 : Nat} {x_4 : Nat} {i_2 : Nat} {inputs : mxxMat1 × mxxMat1 × mxxMat1 × mxxMat1 × mxxMat1 × mxxMat1 × mxxMat1 × mxxMat1 × Unit} {outputs : mxxMat2 × mxxMat2 × Unit} {L : MxxRuntime.RegularLayout modulus_0}
    (hL : backend.regularLayout modulus_0 8 = some L) (hm : 1 * L.digitCount = 25)
    (h : scope_488 backend model params x_3 x_4 i_2 inputs outputs) :
    ∀ t : Fin 2, RefreshTopProof.Gen.castRow
        (![outputs.1, outputs.2.1] t : Mxx.Primitives.ExactMatrix modulus_0 8 (1 * 1) ((25 + 25) * 1)) =
      RefreshTopProof.Gen.placeCol (25 + 25) i_2
        (LHProof.laneAt (LHProof.decOf L hm) (![inputs.1, inputs.2.2.2.2.2.2.1] t) (![inputs.2.2.2.1, inputs.2.2.2.2.2.2.2.1] t)
          ![inputs.2.1, inputs.2.2.1] ![inputs.2.2.2.2.1, inputs.2.2.2.2.2.1] i_2) := by
  obtain ⟨w_4_0, w_6_0, w_7_0, w_8_0, w_9_0, w_13_0, w_15_0, w_16_0, w_17_0, w_18_0, w_21_0, w_27_0, hc0, hc1⟩ := h

  have hj : i_2 < 25 + 25 := by
    have := hc0.2.1
    simp only [Int.ofNat_eq_natCast] at this
    omega
  have hout := hc1.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  subst hout
  exact LHProof.lane2' (q := modulus_0) (n := 8) (m := 25) (c := 25) (by norm_num) hL hm
    (by norm_num) (by norm_num [modulus_0]) hj hc0.2.2.2.2.2.2.2.2.2.2.2.1 hc0.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1 hc0.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1 hc0.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1 hc0.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1 hc1.2.2.2.1 hc1.2.2.2.2.2.2.2.2.2.2.2.2.1 hc1.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1 hc1.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1 hc1.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
    (fun t ↦ by fin_cases t <;> first | exact hc1.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1 | exact hc1.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1)
/-- The column-action lane `scope_489`. -/
theorem scope_489.lane {backend : MxxRuntime.BackendContext} {model : MxxRuntime.HashModel} {params : Params} {x_3 : Nat} {x_4 : Nat} {i_2 : Nat} {inputs : mxxMat1 × mxxMat1 × mxxMat1 × mxxMat1 × mxxMat1 × mxxMat1 × mxxMat1 × mxxMat1 × Unit} {outputs : mxxMat2 × mxxMat2 × Unit} {L : MxxRuntime.RegularLayout modulus_0}
    (hL : backend.regularLayout modulus_0 8 = some L) (hm : 1 * L.digitCount = 25)
    (h : scope_489 backend model params x_3 x_4 i_2 inputs outputs) :
    ∀ t : Fin 2, RefreshTopProof.Gen.castRow
        (![outputs.1, outputs.2.1] t : Mxx.Primitives.ExactMatrix modulus_0 8 (1 * 1) ((25 + 25) * 1)) =
      RefreshTopProof.Gen.placeCol (25 + 25) i_2
        (LHProof.laneAt (LHProof.decOf L hm) (![inputs.1, inputs.2.2.2.2.2.2.1] t) (![inputs.2.2.2.1, inputs.2.2.2.2.2.2.2.1] t)
          ![inputs.2.1, inputs.2.2.1] ![inputs.2.2.2.2.1, inputs.2.2.2.2.2.1] i_2) := by
  obtain ⟨w_4_0, w_6_0, w_7_0, w_8_0, w_9_0, w_13_0, w_15_0, w_16_0, w_17_0, w_18_0, w_21_0, w_27_0, hc0, hc1⟩ := h

  have hj : i_2 < 25 + 25 := by
    have := hc0.2.1
    simp only [Int.ofNat_eq_natCast] at this
    omega
  have hout := hc1.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  subst hout
  exact LHProof.lane2' (q := modulus_0) (n := 8) (m := 25) (c := 25) (by norm_num) hL hm
    (by norm_num) (by norm_num [modulus_0]) hj hc0.2.2.2.2.2.2.2.2.2.2.2.1 hc0.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1 hc0.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1 hc0.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1 hc0.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1 hc1.2.2.2.1 hc1.2.2.2.2.2.2.2.2.2.2.2.2.1 hc1.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1 hc1.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1 hc1.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
    (fun t ↦ by fin_cases t <;> first | exact hc1.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1 | exact hc1.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1)
/-- The column-action lane `scope_490`. -/
theorem scope_490.lane {backend : MxxRuntime.BackendContext} {model : MxxRuntime.HashModel} {params : Params} {x_3 : Nat} {x_4 : Nat} {i_2 : Nat} {inputs : mxxMat1 × mxxMat1 × mxxMat1 × mxxMat1 × mxxMat1 × mxxMat1 × mxxMat1 × mxxMat1 × Unit} {outputs : mxxMat2 × mxxMat2 × Unit} {L : MxxRuntime.RegularLayout modulus_0}
    (hL : backend.regularLayout modulus_0 8 = some L) (hm : 1 * L.digitCount = 25)
    (h : scope_490 backend model params x_3 x_4 i_2 inputs outputs) :
    ∀ t : Fin 2, RefreshTopProof.Gen.castRow
        (![outputs.1, outputs.2.1] t : Mxx.Primitives.ExactMatrix modulus_0 8 (1 * 1) ((25 + 25) * 1)) =
      RefreshTopProof.Gen.placeCol (25 + 25) i_2
        (LHProof.laneAt (LHProof.decOf L hm) (![inputs.1, inputs.2.2.2.2.2.2.1] t) (![inputs.2.2.2.1, inputs.2.2.2.2.2.2.2.1] t)
          ![inputs.2.1, inputs.2.2.1] ![inputs.2.2.2.2.1, inputs.2.2.2.2.2.1] i_2) := by
  obtain ⟨w_4_0, w_6_0, w_7_0, w_8_0, w_9_0, w_13_0, w_15_0, w_16_0, w_17_0, w_18_0, w_21_0, w_27_0, hc0, hc1⟩ := h

  have hj : i_2 < 25 + 25 := by
    have := hc0.2.1
    simp only [Int.ofNat_eq_natCast] at this
    omega
  have hout := hc1.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  subst hout
  exact LHProof.lane2' (q := modulus_0) (n := 8) (m := 25) (c := 25) (by norm_num) hL hm
    (by norm_num) (by norm_num [modulus_0]) hj hc0.2.2.2.2.2.2.2.2.2.2.2.1 hc0.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1 hc0.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1 hc0.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1 hc0.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1 hc1.2.2.2.1 hc1.2.2.2.2.2.2.2.2.2.2.2.2.1 hc1.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1 hc1.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1 hc1.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
    (fun t ↦ by fin_cases t <;> first | exact hc1.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1 | exact hc1.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1)
/-- The column-action lane `scope_491`. -/
theorem scope_491.lane {backend : MxxRuntime.BackendContext} {model : MxxRuntime.HashModel} {params : Params} {x_3 : Nat} {x_4 : Nat} {i_2 : Nat} {inputs : mxxMat1 × mxxMat1 × mxxMat1 × mxxMat1 × mxxMat1 × mxxMat1 × mxxMat1 × mxxMat1 × Unit} {outputs : mxxMat2 × mxxMat2 × Unit} {L : MxxRuntime.RegularLayout modulus_0}
    (hL : backend.regularLayout modulus_0 8 = some L) (hm : 1 * L.digitCount = 25)
    (h : scope_491 backend model params x_3 x_4 i_2 inputs outputs) :
    ∀ t : Fin 2, RefreshTopProof.Gen.castRow
        (![outputs.1, outputs.2.1] t : Mxx.Primitives.ExactMatrix modulus_0 8 (1 * 1) ((25 + 25) * 1)) =
      RefreshTopProof.Gen.placeCol (25 + 25) i_2
        (LHProof.laneAt (LHProof.decOf L hm) (![inputs.1, inputs.2.2.2.2.2.2.1] t) (![inputs.2.2.2.1, inputs.2.2.2.2.2.2.2.1] t)
          ![inputs.2.1, inputs.2.2.1] ![inputs.2.2.2.2.1, inputs.2.2.2.2.2.1] i_2) := by
  obtain ⟨w_4_0, w_6_0, w_7_0, w_8_0, w_9_0, w_13_0, w_15_0, w_16_0, w_17_0, w_18_0, w_21_0, w_27_0, hc0, hc1⟩ := h

  have hj : i_2 < 25 + 25 := by
    have := hc0.2.1
    simp only [Int.ofNat_eq_natCast] at this
    omega
  have hout := hc1.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  subst hout
  exact LHProof.lane2' (q := modulus_0) (n := 8) (m := 25) (c := 25) (by norm_num) hL hm
    (by norm_num) (by norm_num [modulus_0]) hj hc0.2.2.2.2.2.2.2.2.2.2.2.1 hc0.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1 hc0.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1 hc0.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1 hc0.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1 hc1.2.2.2.1 hc1.2.2.2.2.2.2.2.2.2.2.2.2.1 hc1.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1 hc1.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1 hc1.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
    (fun t ↦ by fin_cases t <;> first | exact hc1.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1 | exact hc1.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1)
/-- The column-action lane `scope_492`. -/
theorem scope_492.lane {backend : MxxRuntime.BackendContext} {model : MxxRuntime.HashModel} {params : Params} {x_3 : Nat} {x_4 : Nat} {i_2 : Nat} {inputs : mxxMat1 × mxxMat1 × mxxMat1 × mxxMat1 × mxxMat1 × mxxMat1 × mxxMat1 × mxxMat1 × Unit} {outputs : mxxMat2 × mxxMat2 × Unit} {L : MxxRuntime.RegularLayout modulus_0}
    (hL : backend.regularLayout modulus_0 8 = some L) (hm : 1 * L.digitCount = 25)
    (h : scope_492 backend model params x_3 x_4 i_2 inputs outputs) :
    ∀ t : Fin 2, RefreshTopProof.Gen.castRow
        (![outputs.1, outputs.2.1] t : Mxx.Primitives.ExactMatrix modulus_0 8 (1 * 1) ((25 + 25) * 1)) =
      RefreshTopProof.Gen.placeCol (25 + 25) i_2
        (LHProof.laneAt (LHProof.decOf L hm) (![inputs.1, inputs.2.2.2.2.2.2.1] t) (![inputs.2.2.2.1, inputs.2.2.2.2.2.2.2.1] t)
          ![inputs.2.1, inputs.2.2.1] ![inputs.2.2.2.2.1, inputs.2.2.2.2.2.1] i_2) := by
  obtain ⟨w_4_0, w_6_0, w_7_0, w_8_0, w_9_0, w_13_0, w_15_0, w_16_0, w_17_0, w_18_0, w_21_0, w_27_0, hc0, hc1⟩ := h

  have hj : i_2 < 25 + 25 := by
    have := hc0.2.1
    simp only [Int.ofNat_eq_natCast] at this
    omega
  have hout := hc1.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  subst hout
  exact LHProof.lane2' (q := modulus_0) (n := 8) (m := 25) (c := 25) (by norm_num) hL hm
    (by norm_num) (by norm_num [modulus_0]) hj hc0.2.2.2.2.2.2.2.2.2.2.2.1 hc0.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1 hc0.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1 hc0.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1 hc0.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1 hc1.2.2.2.1 hc1.2.2.2.2.2.2.2.2.2.2.2.2.1 hc1.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1 hc1.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1 hc1.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
    (fun t ↦ by fin_cases t <;> first | exact hc1.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1 | exact hc1.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1)
/-- The column-action lane `scope_493`. -/
theorem scope_493.lane {backend : MxxRuntime.BackendContext} {model : MxxRuntime.HashModel} {params : Params} {x_3 : Nat} {x_4 : Nat} {i_2 : Nat} {inputs : mxxMat1 × mxxMat1 × mxxMat1 × mxxMat1 × mxxMat1 × mxxMat1 × mxxMat1 × mxxMat1 × Unit} {outputs : mxxMat2 × mxxMat2 × Unit} {L : MxxRuntime.RegularLayout modulus_0}
    (hL : backend.regularLayout modulus_0 8 = some L) (hm : 1 * L.digitCount = 25)
    (h : scope_493 backend model params x_3 x_4 i_2 inputs outputs) :
    ∀ t : Fin 2, RefreshTopProof.Gen.castRow
        (![outputs.1, outputs.2.1] t : Mxx.Primitives.ExactMatrix modulus_0 8 (1 * 1) ((25 + 25) * 1)) =
      RefreshTopProof.Gen.placeCol (25 + 25) i_2
        (LHProof.laneAt (LHProof.decOf L hm) (![inputs.1, inputs.2.2.2.2.2.2.1] t) (![inputs.2.2.2.1, inputs.2.2.2.2.2.2.2.1] t)
          ![inputs.2.1, inputs.2.2.1] ![inputs.2.2.2.2.1, inputs.2.2.2.2.2.1] i_2) := by
  obtain ⟨w_4_0, w_6_0, w_7_0, w_8_0, w_9_0, w_13_0, w_15_0, w_16_0, w_17_0, w_18_0, w_21_0, w_27_0, hc0, hc1⟩ := h

  have hj : i_2 < 25 + 25 := by
    have := hc0.2.1
    simp only [Int.ofNat_eq_natCast] at this
    omega
  have hout := hc1.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  subst hout
  exact LHProof.lane2' (q := modulus_0) (n := 8) (m := 25) (c := 25) (by norm_num) hL hm
    (by norm_num) (by norm_num [modulus_0]) hj hc0.2.2.2.2.2.2.2.2.2.2.2.1 hc0.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1 hc0.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1 hc0.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1 hc0.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1 hc1.2.2.2.1 hc1.2.2.2.2.2.2.2.2.2.2.2.2.1 hc1.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1 hc1.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1 hc1.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
    (fun t ↦ by fin_cases t <;> first | exact hc1.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1 | exact hc1.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1)
/-- The column-action lane `scope_494`. -/
theorem scope_494.lane {backend : MxxRuntime.BackendContext} {model : MxxRuntime.HashModel} {params : Params} {x_3 : Nat} {x_4 : Nat} {i_2 : Nat} {inputs : mxxMat1 × mxxMat1 × mxxMat1 × mxxMat1 × mxxMat1 × mxxMat1 × mxxMat1 × mxxMat1 × Unit} {outputs : mxxMat2 × mxxMat2 × Unit} {L : MxxRuntime.RegularLayout modulus_0}
    (hL : backend.regularLayout modulus_0 8 = some L) (hm : 1 * L.digitCount = 25)
    (h : scope_494 backend model params x_3 x_4 i_2 inputs outputs) :
    ∀ t : Fin 2, RefreshTopProof.Gen.castRow
        (![outputs.1, outputs.2.1] t : Mxx.Primitives.ExactMatrix modulus_0 8 (1 * 1) ((25 + 25) * 1)) =
      RefreshTopProof.Gen.placeCol (25 + 25) i_2
        (LHProof.laneAt (LHProof.decOf L hm) (![inputs.1, inputs.2.2.2.2.2.2.1] t) (![inputs.2.2.2.1, inputs.2.2.2.2.2.2.2.1] t)
          ![inputs.2.1, inputs.2.2.1] ![inputs.2.2.2.2.1, inputs.2.2.2.2.2.1] i_2) := by
  obtain ⟨w_4_0, w_6_0, w_7_0, w_8_0, w_9_0, w_13_0, w_15_0, w_16_0, w_17_0, w_18_0, w_21_0, w_27_0, hc0, hc1⟩ := h

  have hj : i_2 < 25 + 25 := by
    have := hc0.2.1
    simp only [Int.ofNat_eq_natCast] at this
    omega
  have hout := hc1.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  subst hout
  exact LHProof.lane2' (q := modulus_0) (n := 8) (m := 25) (c := 25) (by norm_num) hL hm
    (by norm_num) (by norm_num [modulus_0]) hj hc0.2.2.2.2.2.2.2.2.2.2.2.1 hc0.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1 hc0.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1 hc0.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1 hc0.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1 hc1.2.2.2.1 hc1.2.2.2.2.2.2.2.2.2.2.2.2.1 hc1.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1 hc1.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1 hc1.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
    (fun t ↦ by fin_cases t <;> first | exact hc1.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1 | exact hc1.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1)
/-- The column-action lane `scope_495`. -/
theorem scope_495.lane {backend : MxxRuntime.BackendContext} {model : MxxRuntime.HashModel} {params : Params} {x_3 : Nat} {x_4 : Nat} {i_2 : Nat} {inputs : mxxMat1 × mxxMat1 × mxxMat1 × mxxMat1 × mxxMat1 × mxxMat1 × mxxMat1 × mxxMat1 × Unit} {outputs : mxxMat2 × mxxMat2 × Unit} {L : MxxRuntime.RegularLayout modulus_0}
    (hL : backend.regularLayout modulus_0 8 = some L) (hm : 1 * L.digitCount = 25)
    (h : scope_495 backend model params x_3 x_4 i_2 inputs outputs) :
    ∀ t : Fin 2, RefreshTopProof.Gen.castRow
        (![outputs.1, outputs.2.1] t : Mxx.Primitives.ExactMatrix modulus_0 8 (1 * 1) ((25 + 25) * 1)) =
      RefreshTopProof.Gen.placeCol (25 + 25) i_2
        (LHProof.laneAt (LHProof.decOf L hm) (![inputs.1, inputs.2.2.2.2.2.2.1] t) (![inputs.2.2.2.1, inputs.2.2.2.2.2.2.2.1] t)
          ![inputs.2.1, inputs.2.2.1] ![inputs.2.2.2.2.1, inputs.2.2.2.2.2.1] i_2) := by
  obtain ⟨w_4_0, w_6_0, w_7_0, w_8_0, w_9_0, w_13_0, w_15_0, w_16_0, w_17_0, w_18_0, w_21_0, w_27_0, hc0, hc1⟩ := h

  have hj : i_2 < 25 + 25 := by
    have := hc0.2.1
    simp only [Int.ofNat_eq_natCast] at this
    omega
  have hout := hc1.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  subst hout
  exact LHProof.lane2' (q := modulus_0) (n := 8) (m := 25) (c := 25) (by norm_num) hL hm
    (by norm_num) (by norm_num [modulus_0]) hj hc0.2.2.2.2.2.2.2.2.2.2.2.1 hc0.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1 hc0.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1 hc0.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1 hc0.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1 hc1.2.2.2.1 hc1.2.2.2.2.2.2.2.2.2.2.2.2.1 hc1.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1 hc1.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1 hc1.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
    (fun t ↦ by fin_cases t <;> first | exact hc1.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1 | exact hc1.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1)
/-- The column-action lane `scope_496`. -/
theorem scope_496.lane {backend : MxxRuntime.BackendContext} {model : MxxRuntime.HashModel} {params : Params} {x_3 : Nat} {x_4 : Nat} {i_2 : Nat} {inputs : mxxMat1 × mxxMat1 × mxxMat1 × mxxMat1 × mxxMat1 × mxxMat1 × mxxMat1 × mxxMat1 × Unit} {outputs : mxxMat2 × mxxMat2 × Unit} {L : MxxRuntime.RegularLayout modulus_0}
    (hL : backend.regularLayout modulus_0 8 = some L) (hm : 1 * L.digitCount = 25)
    (h : scope_496 backend model params x_3 x_4 i_2 inputs outputs) :
    ∀ t : Fin 2, RefreshTopProof.Gen.castRow
        (![outputs.1, outputs.2.1] t : Mxx.Primitives.ExactMatrix modulus_0 8 (1 * 1) ((25 + 25) * 1)) =
      RefreshTopProof.Gen.placeCol (25 + 25) i_2
        (LHProof.laneAt (LHProof.decOf L hm) (![inputs.1, inputs.2.2.2.2.2.2.1] t) (![inputs.2.2.2.1, inputs.2.2.2.2.2.2.2.1] t)
          ![inputs.2.1, inputs.2.2.1] ![inputs.2.2.2.2.1, inputs.2.2.2.2.2.1] i_2) := by
  obtain ⟨w_4_0, w_6_0, w_7_0, w_8_0, w_9_0, w_13_0, w_15_0, w_16_0, w_17_0, w_18_0, w_21_0, w_27_0, hc0, hc1⟩ := h

  have hj : i_2 < 25 + 25 := by
    have := hc0.2.1
    simp only [Int.ofNat_eq_natCast] at this
    omega
  have hout := hc1.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  subst hout
  exact LHProof.lane2' (q := modulus_0) (n := 8) (m := 25) (c := 25) (by norm_num) hL hm
    (by norm_num) (by norm_num [modulus_0]) hj hc0.2.2.2.2.2.2.2.2.2.2.2.1 hc0.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1 hc0.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1 hc0.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1 hc0.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1 hc1.2.2.2.1 hc1.2.2.2.2.2.2.2.2.2.2.2.2.1 hc1.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1 hc1.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1 hc1.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
    (fun t ↦ by fin_cases t <;> first | exact hc1.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1 | exact hc1.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1)
/-- The column-action lane `scope_497`. -/
theorem scope_497.lane {backend : MxxRuntime.BackendContext} {model : MxxRuntime.HashModel} {params : Params} {x_3 : Nat} {x_4 : Nat} {i_2 : Nat} {inputs : mxxMat1 × mxxMat1 × mxxMat1 × mxxMat1 × mxxMat1 × mxxMat1 × mxxMat1 × mxxMat1 × Unit} {outputs : mxxMat2 × mxxMat2 × Unit} {L : MxxRuntime.RegularLayout modulus_0}
    (hL : backend.regularLayout modulus_0 8 = some L) (hm : 1 * L.digitCount = 25)
    (h : scope_497 backend model params x_3 x_4 i_2 inputs outputs) :
    ∀ t : Fin 2, RefreshTopProof.Gen.castRow
        (![outputs.1, outputs.2.1] t : Mxx.Primitives.ExactMatrix modulus_0 8 (1 * 1) ((25 + 25) * 1)) =
      RefreshTopProof.Gen.placeCol (25 + 25) i_2
        (LHProof.laneAt (LHProof.decOf L hm) (![inputs.1, inputs.2.2.2.2.2.2.1] t) (![inputs.2.2.2.1, inputs.2.2.2.2.2.2.2.1] t)
          ![inputs.2.1, inputs.2.2.1] ![inputs.2.2.2.2.1, inputs.2.2.2.2.2.1] i_2) := by
  obtain ⟨w_4_0, w_6_0, w_7_0, w_8_0, w_9_0, w_13_0, w_15_0, w_16_0, w_17_0, w_18_0, w_21_0, w_27_0, hc0, hc1⟩ := h

  have hj : i_2 < 25 + 25 := by
    have := hc0.2.1
    simp only [Int.ofNat_eq_natCast] at this
    omega
  have hout := hc1.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  subst hout
  exact LHProof.lane2' (q := modulus_0) (n := 8) (m := 25) (c := 25) (by norm_num) hL hm
    (by norm_num) (by norm_num [modulus_0]) hj hc0.2.2.2.2.2.2.2.2.2.2.2.1 hc0.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1 hc0.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1 hc0.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1 hc0.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1 hc1.2.2.2.1 hc1.2.2.2.2.2.2.2.2.2.2.2.2.1 hc1.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1 hc1.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1 hc1.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
    (fun t ↦ by fin_cases t <;> first | exact hc1.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1 | exact hc1.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1)
/-- The column-action lane `scope_498`. -/
theorem scope_498.lane {backend : MxxRuntime.BackendContext} {model : MxxRuntime.HashModel} {params : Params} {x_3 : Nat} {x_4 : Nat} {i_2 : Nat} {inputs : mxxMat1 × mxxMat1 × mxxMat1 × mxxMat1 × mxxMat1 × mxxMat1 × mxxMat1 × mxxMat1 × Unit} {outputs : mxxMat2 × mxxMat2 × Unit} {L : MxxRuntime.RegularLayout modulus_0}
    (hL : backend.regularLayout modulus_0 8 = some L) (hm : 1 * L.digitCount = 25)
    (h : scope_498 backend model params x_3 x_4 i_2 inputs outputs) :
    ∀ t : Fin 2, RefreshTopProof.Gen.castRow
        (![outputs.1, outputs.2.1] t : Mxx.Primitives.ExactMatrix modulus_0 8 (1 * 1) ((25 + 25) * 1)) =
      RefreshTopProof.Gen.placeCol (25 + 25) i_2
        (LHProof.laneAt (LHProof.decOf L hm) (![inputs.1, inputs.2.2.2.2.2.2.1] t) (![inputs.2.2.2.1, inputs.2.2.2.2.2.2.2.1] t)
          ![inputs.2.1, inputs.2.2.1] ![inputs.2.2.2.2.1, inputs.2.2.2.2.2.1] i_2) := by
  obtain ⟨w_4_0, w_6_0, w_7_0, w_8_0, w_9_0, w_13_0, w_15_0, w_16_0, w_17_0, w_18_0, w_21_0, w_27_0, hc0, hc1⟩ := h

  have hj : i_2 < 25 + 25 := by
    have := hc0.2.1
    simp only [Int.ofNat_eq_natCast] at this
    omega
  have hout := hc1.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  subst hout
  exact LHProof.lane2' (q := modulus_0) (n := 8) (m := 25) (c := 25) (by norm_num) hL hm
    (by norm_num) (by norm_num [modulus_0]) hj hc0.2.2.2.2.2.2.2.2.2.2.2.1 hc0.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1 hc0.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1 hc0.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1 hc0.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1 hc1.2.2.2.1 hc1.2.2.2.2.2.2.2.2.2.2.2.2.1 hc1.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1 hc1.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1 hc1.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
    (fun t ↦ by fin_cases t <;> first | exact hc1.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1 | exact hc1.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1)
/-- The column-action lane `scope_499`. -/
theorem scope_499.lane {backend : MxxRuntime.BackendContext} {model : MxxRuntime.HashModel} {params : Params} {x_3 : Nat} {x_4 : Nat} {i_2 : Nat} {inputs : mxxMat1 × mxxMat1 × mxxMat1 × mxxMat1 × mxxMat1 × mxxMat1 × mxxMat1 × mxxMat1 × Unit} {outputs : mxxMat2 × mxxMat2 × Unit} {L : MxxRuntime.RegularLayout modulus_0}
    (hL : backend.regularLayout modulus_0 8 = some L) (hm : 1 * L.digitCount = 25)
    (h : scope_499 backend model params x_3 x_4 i_2 inputs outputs) :
    ∀ t : Fin 2, RefreshTopProof.Gen.castRow
        (![outputs.1, outputs.2.1] t : Mxx.Primitives.ExactMatrix modulus_0 8 (1 * 1) ((25 + 25) * 1)) =
      RefreshTopProof.Gen.placeCol (25 + 25) i_2
        (LHProof.laneAt (LHProof.decOf L hm) (![inputs.1, inputs.2.2.2.2.2.2.1] t) (![inputs.2.2.2.1, inputs.2.2.2.2.2.2.2.1] t)
          ![inputs.2.1, inputs.2.2.1] ![inputs.2.2.2.2.1, inputs.2.2.2.2.2.1] i_2) := by
  obtain ⟨w_4_0, w_6_0, w_7_0, w_8_0, w_9_0, w_13_0, w_15_0, w_16_0, w_17_0, w_18_0, w_21_0, w_27_0, hc0, hc1⟩ := h

  have hj : i_2 < 25 + 25 := by
    have := hc0.2.1
    simp only [Int.ofNat_eq_natCast] at this
    omega
  have hout := hc1.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  subst hout
  exact LHProof.lane2' (q := modulus_0) (n := 8) (m := 25) (c := 25) (by norm_num) hL hm
    (by norm_num) (by norm_num [modulus_0]) hj hc0.2.2.2.2.2.2.2.2.2.2.2.1 hc0.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1 hc0.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1 hc0.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1 hc0.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1 hc1.2.2.2.1 hc1.2.2.2.2.2.2.2.2.2.2.2.2.1 hc1.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1 hc1.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1 hc1.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
    (fun t ↦ by fin_cases t <;> first | exact hc1.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1 | exact hc1.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1)
/-- The column-action lane `scope_500`. -/
theorem scope_500.lane {backend : MxxRuntime.BackendContext} {model : MxxRuntime.HashModel} {params : Params} {x_3 : Nat} {x_4 : Nat} {i_2 : Nat} {inputs : mxxMat1 × mxxMat1 × mxxMat1 × mxxMat1 × mxxMat1 × mxxMat1 × mxxMat1 × mxxMat1 × Unit} {outputs : mxxMat2 × mxxMat2 × Unit} {L : MxxRuntime.RegularLayout modulus_0}
    (hL : backend.regularLayout modulus_0 8 = some L) (hm : 1 * L.digitCount = 25)
    (h : scope_500 backend model params x_3 x_4 i_2 inputs outputs) :
    ∀ t : Fin 2, RefreshTopProof.Gen.castRow
        (![outputs.1, outputs.2.1] t : Mxx.Primitives.ExactMatrix modulus_0 8 (1 * 1) ((25 + 25) * 1)) =
      RefreshTopProof.Gen.placeCol (25 + 25) i_2
        (LHProof.laneAt (LHProof.decOf L hm) (![inputs.1, inputs.2.2.2.2.2.2.1] t) (![inputs.2.2.2.1, inputs.2.2.2.2.2.2.2.1] t)
          ![inputs.2.1, inputs.2.2.1] ![inputs.2.2.2.2.1, inputs.2.2.2.2.2.1] i_2) := by
  obtain ⟨w_4_0, w_6_0, w_7_0, w_8_0, w_9_0, w_13_0, w_15_0, w_16_0, w_17_0, w_18_0, w_21_0, w_27_0, hc0, hc1⟩ := h

  have hj : i_2 < 25 + 25 := by
    have := hc0.2.1
    simp only [Int.ofNat_eq_natCast] at this
    omega
  have hout := hc1.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  subst hout
  exact LHProof.lane2' (q := modulus_0) (n := 8) (m := 25) (c := 25) (by norm_num) hL hm
    (by norm_num) (by norm_num [modulus_0]) hj hc0.2.2.2.2.2.2.2.2.2.2.2.1 hc0.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1 hc0.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1 hc0.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1 hc0.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1 hc1.2.2.2.1 hc1.2.2.2.2.2.2.2.2.2.2.2.2.1 hc1.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1 hc1.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1 hc1.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
    (fun t ↦ by fin_cases t <;> first | exact hc1.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1 | exact hc1.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1)
/-- The column-action lane `scope_501`. -/
theorem scope_501.lane {backend : MxxRuntime.BackendContext} {model : MxxRuntime.HashModel} {params : Params} {x_3 : Nat} {x_4 : Nat} {i_2 : Nat} {inputs : mxxMat1 × mxxMat1 × mxxMat1 × mxxMat1 × mxxMat1 × mxxMat1 × mxxMat1 × mxxMat1 × Unit} {outputs : mxxMat2 × mxxMat2 × Unit} {L : MxxRuntime.RegularLayout modulus_0}
    (hL : backend.regularLayout modulus_0 8 = some L) (hm : 1 * L.digitCount = 25)
    (h : scope_501 backend model params x_3 x_4 i_2 inputs outputs) :
    ∀ t : Fin 2, RefreshTopProof.Gen.castRow
        (![outputs.1, outputs.2.1] t : Mxx.Primitives.ExactMatrix modulus_0 8 (1 * 1) ((25 + 25) * 1)) =
      RefreshTopProof.Gen.placeCol (25 + 25) i_2
        (LHProof.laneAt (LHProof.decOf L hm) (![inputs.1, inputs.2.2.2.2.2.2.1] t) (![inputs.2.2.2.1, inputs.2.2.2.2.2.2.2.1] t)
          ![inputs.2.1, inputs.2.2.1] ![inputs.2.2.2.2.1, inputs.2.2.2.2.2.1] i_2) := by
  obtain ⟨w_4_0, w_6_0, w_7_0, w_8_0, w_9_0, w_13_0, w_15_0, w_16_0, w_17_0, w_18_0, w_21_0, w_27_0, hc0, hc1⟩ := h

  have hj : i_2 < 25 + 25 := by
    have := hc0.2.1
    simp only [Int.ofNat_eq_natCast] at this
    omega
  have hout := hc1.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  subst hout
  exact LHProof.lane2' (q := modulus_0) (n := 8) (m := 25) (c := 25) (by norm_num) hL hm
    (by norm_num) (by norm_num [modulus_0]) hj hc0.2.2.2.2.2.2.2.2.2.2.2.1 hc0.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1 hc0.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1 hc0.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1 hc0.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1 hc1.2.2.2.1 hc1.2.2.2.2.2.2.2.2.2.2.2.2.1 hc1.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1 hc1.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1 hc1.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
    (fun t ↦ by fin_cases t <;> first | exact hc1.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1 | exact hc1.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1)
/-- The column-action lane `scope_502`. -/
theorem scope_502.lane {backend : MxxRuntime.BackendContext} {model : MxxRuntime.HashModel} {params : Params} {x_3 : Nat} {x_4 : Nat} {i_2 : Nat} {inputs : mxxMat1 × mxxMat1 × mxxMat1 × mxxMat1 × mxxMat1 × mxxMat1 × mxxMat1 × mxxMat1 × Unit} {outputs : mxxMat2 × mxxMat2 × Unit} {L : MxxRuntime.RegularLayout modulus_0}
    (hL : backend.regularLayout modulus_0 8 = some L) (hm : 1 * L.digitCount = 25)
    (h : scope_502 backend model params x_3 x_4 i_2 inputs outputs) :
    ∀ t : Fin 2, RefreshTopProof.Gen.castRow
        (![outputs.1, outputs.2.1] t : Mxx.Primitives.ExactMatrix modulus_0 8 (1 * 1) ((25 + 25) * 1)) =
      RefreshTopProof.Gen.placeCol (25 + 25) i_2
        (LHProof.laneAt (LHProof.decOf L hm) (![inputs.1, inputs.2.2.2.2.2.2.1] t) (![inputs.2.2.2.1, inputs.2.2.2.2.2.2.2.1] t)
          ![inputs.2.1, inputs.2.2.1] ![inputs.2.2.2.2.1, inputs.2.2.2.2.2.1] i_2) := by
  obtain ⟨w_4_0, w_6_0, w_7_0, w_8_0, w_9_0, w_13_0, w_15_0, w_16_0, w_17_0, w_18_0, w_21_0, w_27_0, hc0, hc1⟩ := h

  have hj : i_2 < 25 + 25 := by
    have := hc0.2.1
    simp only [Int.ofNat_eq_natCast] at this
    omega
  have hout := hc1.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  subst hout
  exact LHProof.lane2' (q := modulus_0) (n := 8) (m := 25) (c := 25) (by norm_num) hL hm
    (by norm_num) (by norm_num [modulus_0]) hj hc0.2.2.2.2.2.2.2.2.2.2.2.1 hc0.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1 hc0.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1 hc0.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1 hc0.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1 hc1.2.2.2.1 hc1.2.2.2.2.2.2.2.2.2.2.2.2.1 hc1.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1 hc1.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1 hc1.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
    (fun t ↦ by fin_cases t <;> first | exact hc1.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1 | exact hc1.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1)
/-- The column-action lane `scope_503`. -/
theorem scope_503.lane {backend : MxxRuntime.BackendContext} {model : MxxRuntime.HashModel} {params : Params} {x_3 : Nat} {x_4 : Nat} {i_2 : Nat} {inputs : mxxMat1 × mxxMat1 × mxxMat1 × mxxMat1 × mxxMat1 × mxxMat1 × mxxMat1 × mxxMat1 × Unit} {outputs : mxxMat2 × mxxMat2 × Unit} {L : MxxRuntime.RegularLayout modulus_0}
    (hL : backend.regularLayout modulus_0 8 = some L) (hm : 1 * L.digitCount = 25)
    (h : scope_503 backend model params x_3 x_4 i_2 inputs outputs) :
    ∀ t : Fin 2, RefreshTopProof.Gen.castRow
        (![outputs.1, outputs.2.1] t : Mxx.Primitives.ExactMatrix modulus_0 8 (1 * 1) ((25 + 25) * 1)) =
      RefreshTopProof.Gen.placeCol (25 + 25) i_2
        (LHProof.laneAt (LHProof.decOf L hm) (![inputs.1, inputs.2.2.2.2.2.2.1] t) (![inputs.2.2.2.1, inputs.2.2.2.2.2.2.2.1] t)
          ![inputs.2.1, inputs.2.2.1] ![inputs.2.2.2.2.1, inputs.2.2.2.2.2.1] i_2) := by
  obtain ⟨w_4_0, w_6_0, w_7_0, w_8_0, w_9_0, w_13_0, w_15_0, w_16_0, w_17_0, w_18_0, w_21_0, w_27_0, hc0, hc1⟩ := h

  have hj : i_2 < 25 + 25 := by
    have := hc0.2.1
    simp only [Int.ofNat_eq_natCast] at this
    omega
  have hout := hc1.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  subst hout
  exact LHProof.lane2' (q := modulus_0) (n := 8) (m := 25) (c := 25) (by norm_num) hL hm
    (by norm_num) (by norm_num [modulus_0]) hj hc0.2.2.2.2.2.2.2.2.2.2.2.1 hc0.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1 hc0.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1 hc0.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1 hc0.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1 hc1.2.2.2.1 hc1.2.2.2.2.2.2.2.2.2.2.2.2.1 hc1.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1 hc1.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1 hc1.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
    (fun t ↦ by fin_cases t <;> first | exact hc1.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1 | exact hc1.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1)
/-- The column-action lane `scope_504`. -/
theorem scope_504.lane {backend : MxxRuntime.BackendContext} {model : MxxRuntime.HashModel} {params : Params} {x_3 : Nat} {x_4 : Nat} {i_2 : Nat} {inputs : mxxMat1 × mxxMat1 × mxxMat1 × mxxMat1 × mxxMat1 × mxxMat1 × mxxMat1 × mxxMat1 × Unit} {outputs : mxxMat2 × mxxMat2 × Unit} {L : MxxRuntime.RegularLayout modulus_0}
    (hL : backend.regularLayout modulus_0 8 = some L) (hm : 1 * L.digitCount = 25)
    (h : scope_504 backend model params x_3 x_4 i_2 inputs outputs) :
    ∀ t : Fin 2, RefreshTopProof.Gen.castRow
        (![outputs.1, outputs.2.1] t : Mxx.Primitives.ExactMatrix modulus_0 8 (1 * 1) ((25 + 25) * 1)) =
      RefreshTopProof.Gen.placeCol (25 + 25) i_2
        (LHProof.laneAt (LHProof.decOf L hm) (![inputs.1, inputs.2.2.2.2.2.2.1] t) (![inputs.2.2.2.1, inputs.2.2.2.2.2.2.2.1] t)
          ![inputs.2.1, inputs.2.2.1] ![inputs.2.2.2.2.1, inputs.2.2.2.2.2.1] i_2) := by
  obtain ⟨w_4_0, w_6_0, w_7_0, w_8_0, w_9_0, w_13_0, w_15_0, w_16_0, w_17_0, w_18_0, w_21_0, w_27_0, hc0, hc1⟩ := h

  have hj : i_2 < 25 + 25 := by
    have := hc0.2.1
    simp only [Int.ofNat_eq_natCast] at this
    omega
  have hout := hc1.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  subst hout
  exact LHProof.lane2' (q := modulus_0) (n := 8) (m := 25) (c := 25) (by norm_num) hL hm
    (by norm_num) (by norm_num [modulus_0]) hj hc0.2.2.2.2.2.2.2.2.2.2.2.1 hc0.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1 hc0.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1 hc0.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1 hc0.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1 hc1.2.2.2.1 hc1.2.2.2.2.2.2.2.2.2.2.2.2.1 hc1.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1 hc1.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1 hc1.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
    (fun t ↦ by fin_cases t <;> first | exact hc1.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1 | exact hc1.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1)
/-- The column-action lane `scope_505`. -/
theorem scope_505.lane {backend : MxxRuntime.BackendContext} {model : MxxRuntime.HashModel} {params : Params} {x_3 : Nat} {x_4 : Nat} {i_2 : Nat} {inputs : mxxMat1 × mxxMat1 × mxxMat1 × mxxMat1 × mxxMat1 × mxxMat1 × mxxMat1 × mxxMat1 × Unit} {outputs : mxxMat2 × mxxMat2 × Unit} {L : MxxRuntime.RegularLayout modulus_0}
    (hL : backend.regularLayout modulus_0 8 = some L) (hm : 1 * L.digitCount = 25)
    (h : scope_505 backend model params x_3 x_4 i_2 inputs outputs) :
    ∀ t : Fin 2, RefreshTopProof.Gen.castRow
        (![outputs.1, outputs.2.1] t : Mxx.Primitives.ExactMatrix modulus_0 8 (1 * 1) ((25 + 25) * 1)) =
      RefreshTopProof.Gen.placeCol (25 + 25) i_2
        (LHProof.laneAt (LHProof.decOf L hm) (![inputs.1, inputs.2.2.2.2.2.2.1] t) (![inputs.2.2.2.1, inputs.2.2.2.2.2.2.2.1] t)
          ![inputs.2.1, inputs.2.2.1] ![inputs.2.2.2.2.1, inputs.2.2.2.2.2.1] i_2) := by
  obtain ⟨w_4_0, w_6_0, w_7_0, w_8_0, w_9_0, w_13_0, w_15_0, w_16_0, w_17_0, w_18_0, w_21_0, w_27_0, hc0, hc1⟩ := h

  have hj : i_2 < 25 + 25 := by
    have := hc0.2.1
    simp only [Int.ofNat_eq_natCast] at this
    omega
  have hout := hc1.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  subst hout
  exact LHProof.lane2' (q := modulus_0) (n := 8) (m := 25) (c := 25) (by norm_num) hL hm
    (by norm_num) (by norm_num [modulus_0]) hj hc0.2.2.2.2.2.2.2.2.2.2.2.1 hc0.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1 hc0.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1 hc0.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1 hc0.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1 hc1.2.2.2.1 hc1.2.2.2.2.2.2.2.2.2.2.2.2.1 hc1.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1 hc1.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1 hc1.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
    (fun t ↦ by fin_cases t <;> first | exact hc1.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1 | exact hc1.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1)
/-- The column-action lane `scope_506`. -/
theorem scope_506.lane {backend : MxxRuntime.BackendContext} {model : MxxRuntime.HashModel} {params : Params} {x_3 : Nat} {x_4 : Nat} {i_2 : Nat} {inputs : mxxMat1 × mxxMat1 × mxxMat1 × mxxMat1 × mxxMat1 × mxxMat1 × mxxMat1 × mxxMat1 × Unit} {outputs : mxxMat2 × mxxMat2 × Unit} {L : MxxRuntime.RegularLayout modulus_0}
    (hL : backend.regularLayout modulus_0 8 = some L) (hm : 1 * L.digitCount = 25)
    (h : scope_506 backend model params x_3 x_4 i_2 inputs outputs) :
    ∀ t : Fin 2, RefreshTopProof.Gen.castRow
        (![outputs.1, outputs.2.1] t : Mxx.Primitives.ExactMatrix modulus_0 8 (1 * 1) ((25 + 25) * 1)) =
      RefreshTopProof.Gen.placeCol (25 + 25) i_2
        (LHProof.laneAt (LHProof.decOf L hm) (![inputs.1, inputs.2.2.2.2.2.2.1] t) (![inputs.2.2.2.1, inputs.2.2.2.2.2.2.2.1] t)
          ![inputs.2.1, inputs.2.2.1] ![inputs.2.2.2.2.1, inputs.2.2.2.2.2.1] i_2) := by
  obtain ⟨w_4_0, w_6_0, w_7_0, w_8_0, w_9_0, w_13_0, w_15_0, w_16_0, w_17_0, w_18_0, w_21_0, w_27_0, hc0, hc1⟩ := h

  have hj : i_2 < 25 + 25 := by
    have := hc0.2.1
    simp only [Int.ofNat_eq_natCast] at this
    omega
  have hout := hc1.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  subst hout
  exact LHProof.lane2' (q := modulus_0) (n := 8) (m := 25) (c := 25) (by norm_num) hL hm
    (by norm_num) (by norm_num [modulus_0]) hj hc0.2.2.2.2.2.2.2.2.2.2.2.1 hc0.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1 hc0.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1 hc0.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1 hc0.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1 hc1.2.2.2.1 hc1.2.2.2.2.2.2.2.2.2.2.2.2.1 hc1.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1 hc1.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1 hc1.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
    (fun t ↦ by fin_cases t <;> first | exact hc1.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1 | exact hc1.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1)
/-- The column-action lane `scope_507`. -/
theorem scope_507.lane {backend : MxxRuntime.BackendContext} {model : MxxRuntime.HashModel} {params : Params} {x_3 : Nat} {x_4 : Nat} {i_2 : Nat} {inputs : mxxMat1 × mxxMat1 × mxxMat1 × mxxMat1 × mxxMat1 × mxxMat1 × mxxMat1 × mxxMat1 × Unit} {outputs : mxxMat2 × mxxMat2 × Unit} {L : MxxRuntime.RegularLayout modulus_0}
    (hL : backend.regularLayout modulus_0 8 = some L) (hm : 1 * L.digitCount = 25)
    (h : scope_507 backend model params x_3 x_4 i_2 inputs outputs) :
    ∀ t : Fin 2, RefreshTopProof.Gen.castRow
        (![outputs.1, outputs.2.1] t : Mxx.Primitives.ExactMatrix modulus_0 8 (1 * 1) ((25 + 25) * 1)) =
      RefreshTopProof.Gen.placeCol (25 + 25) i_2
        (LHProof.laneAt (LHProof.decOf L hm) (![inputs.1, inputs.2.2.2.2.2.2.1] t) (![inputs.2.2.2.1, inputs.2.2.2.2.2.2.2.1] t)
          ![inputs.2.1, inputs.2.2.1] ![inputs.2.2.2.2.1, inputs.2.2.2.2.2.1] i_2) := by
  obtain ⟨w_4_0, w_6_0, w_7_0, w_8_0, w_9_0, w_13_0, w_15_0, w_16_0, w_17_0, w_18_0, w_21_0, w_27_0, hc0, hc1⟩ := h

  have hj : i_2 < 25 + 25 := by
    have := hc0.2.1
    simp only [Int.ofNat_eq_natCast] at this
    omega
  have hout := hc1.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  subst hout
  exact LHProof.lane2' (q := modulus_0) (n := 8) (m := 25) (c := 25) (by norm_num) hL hm
    (by norm_num) (by norm_num [modulus_0]) hj hc0.2.2.2.2.2.2.2.2.2.2.2.1 hc0.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1 hc0.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1 hc0.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1 hc0.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1 hc1.2.2.2.1 hc1.2.2.2.2.2.2.2.2.2.2.2.2.1 hc1.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1 hc1.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1 hc1.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
    (fun t ↦ by fin_cases t <;> first | exact hc1.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1 | exact hc1.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1)
/-- The column-action lane `scope_508`. -/
theorem scope_508.lane {backend : MxxRuntime.BackendContext} {model : MxxRuntime.HashModel} {params : Params} {x_3 : Nat} {x_4 : Nat} {i_2 : Nat} {inputs : mxxMat1 × mxxMat1 × mxxMat1 × mxxMat1 × mxxMat1 × mxxMat1 × mxxMat1 × mxxMat1 × Unit} {outputs : mxxMat2 × mxxMat2 × Unit} {L : MxxRuntime.RegularLayout modulus_0}
    (hL : backend.regularLayout modulus_0 8 = some L) (hm : 1 * L.digitCount = 25)
    (h : scope_508 backend model params x_3 x_4 i_2 inputs outputs) :
    ∀ t : Fin 2, RefreshTopProof.Gen.castRow
        (![outputs.1, outputs.2.1] t : Mxx.Primitives.ExactMatrix modulus_0 8 (1 * 1) ((25 + 25) * 1)) =
      RefreshTopProof.Gen.placeCol (25 + 25) i_2
        (LHProof.laneAt (LHProof.decOf L hm) (![inputs.1, inputs.2.2.2.2.2.2.1] t) (![inputs.2.2.2.1, inputs.2.2.2.2.2.2.2.1] t)
          ![inputs.2.1, inputs.2.2.1] ![inputs.2.2.2.2.1, inputs.2.2.2.2.2.1] i_2) := by
  obtain ⟨w_4_0, w_6_0, w_7_0, w_8_0, w_9_0, w_13_0, w_15_0, w_16_0, w_17_0, w_18_0, w_21_0, w_27_0, hc0, hc1⟩ := h

  have hj : i_2 < 25 + 25 := by
    have := hc0.2.1
    simp only [Int.ofNat_eq_natCast] at this
    omega
  have hout := hc1.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  subst hout
  exact LHProof.lane2' (q := modulus_0) (n := 8) (m := 25) (c := 25) (by norm_num) hL hm
    (by norm_num) (by norm_num [modulus_0]) hj hc0.2.2.2.2.2.2.2.2.2.2.2.1 hc0.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1 hc0.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1 hc0.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1 hc0.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1 hc1.2.2.2.1 hc1.2.2.2.2.2.2.2.2.2.2.2.2.1 hc1.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1 hc1.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1 hc1.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
    (fun t ↦ by fin_cases t <;> first | exact hc1.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1 | exact hc1.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1)
/-- The column-action lane `scope_509`. -/
theorem scope_509.lane {backend : MxxRuntime.BackendContext} {model : MxxRuntime.HashModel} {params : Params} {x_3 : Nat} {x_4 : Nat} {i_2 : Nat} {inputs : mxxMat1 × mxxMat1 × mxxMat1 × mxxMat1 × mxxMat1 × mxxMat1 × mxxMat1 × mxxMat1 × Unit} {outputs : mxxMat2 × mxxMat2 × Unit} {L : MxxRuntime.RegularLayout modulus_0}
    (hL : backend.regularLayout modulus_0 8 = some L) (hm : 1 * L.digitCount = 25)
    (h : scope_509 backend model params x_3 x_4 i_2 inputs outputs) :
    ∀ t : Fin 2, RefreshTopProof.Gen.castRow
        (![outputs.1, outputs.2.1] t : Mxx.Primitives.ExactMatrix modulus_0 8 (1 * 1) ((25 + 25) * 1)) =
      RefreshTopProof.Gen.placeCol (25 + 25) i_2
        (LHProof.laneAt (LHProof.decOf L hm) (![inputs.1, inputs.2.2.2.2.2.2.1] t) (![inputs.2.2.2.1, inputs.2.2.2.2.2.2.2.1] t)
          ![inputs.2.1, inputs.2.2.1] ![inputs.2.2.2.2.1, inputs.2.2.2.2.2.1] i_2) := by
  obtain ⟨w_4_0, w_6_0, w_7_0, w_8_0, w_9_0, w_13_0, w_15_0, w_16_0, w_17_0, w_18_0, w_21_0, w_27_0, hc0, hc1⟩ := h

  have hj : i_2 < 25 + 25 := by
    have := hc0.2.1
    simp only [Int.ofNat_eq_natCast] at this
    omega
  have hout := hc1.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  subst hout
  exact LHProof.lane2' (q := modulus_0) (n := 8) (m := 25) (c := 25) (by norm_num) hL hm
    (by norm_num) (by norm_num [modulus_0]) hj hc0.2.2.2.2.2.2.2.2.2.2.2.1 hc0.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1 hc0.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1 hc0.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1 hc0.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1 hc1.2.2.2.1 hc1.2.2.2.2.2.2.2.2.2.2.2.2.1 hc1.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1 hc1.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1 hc1.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
    (fun t ↦ by fin_cases t <;> first | exact hc1.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1 | exact hc1.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1)
/-- The column-action lane `scope_510`. -/
theorem scope_510.lane {backend : MxxRuntime.BackendContext} {model : MxxRuntime.HashModel} {params : Params} {x_3 : Nat} {x_4 : Nat} {i_2 : Nat} {inputs : mxxMat1 × mxxMat1 × mxxMat1 × mxxMat1 × mxxMat1 × mxxMat1 × mxxMat1 × mxxMat1 × Unit} {outputs : mxxMat2 × mxxMat2 × Unit} {L : MxxRuntime.RegularLayout modulus_0}
    (hL : backend.regularLayout modulus_0 8 = some L) (hm : 1 * L.digitCount = 25)
    (h : scope_510 backend model params x_3 x_4 i_2 inputs outputs) :
    ∀ t : Fin 2, RefreshTopProof.Gen.castRow
        (![outputs.1, outputs.2.1] t : Mxx.Primitives.ExactMatrix modulus_0 8 (1 * 1) ((25 + 25) * 1)) =
      RefreshTopProof.Gen.placeCol (25 + 25) i_2
        (LHProof.laneAt (LHProof.decOf L hm) (![inputs.1, inputs.2.2.2.2.2.2.1] t) (![inputs.2.2.2.1, inputs.2.2.2.2.2.2.2.1] t)
          ![inputs.2.1, inputs.2.2.1] ![inputs.2.2.2.2.1, inputs.2.2.2.2.2.1] i_2) := by
  obtain ⟨w_4_0, w_6_0, w_7_0, w_8_0, w_9_0, w_13_0, w_15_0, w_16_0, w_17_0, w_18_0, w_21_0, w_27_0, hc0, hc1⟩ := h

  have hj : i_2 < 25 + 25 := by
    have := hc0.2.1
    simp only [Int.ofNat_eq_natCast] at this
    omega
  have hout := hc1.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  subst hout
  exact LHProof.lane2' (q := modulus_0) (n := 8) (m := 25) (c := 25) (by norm_num) hL hm
    (by norm_num) (by norm_num [modulus_0]) hj hc0.2.2.2.2.2.2.2.2.2.2.2.1 hc0.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1 hc0.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1 hc0.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1 hc0.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1 hc1.2.2.2.1 hc1.2.2.2.2.2.2.2.2.2.2.2.2.1 hc1.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1 hc1.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1 hc1.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
    (fun t ↦ by fin_cases t <;> first | exact hc1.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1 | exact hc1.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1)
/-- The column-action lane `scope_511`. -/
theorem scope_511.lane {backend : MxxRuntime.BackendContext} {model : MxxRuntime.HashModel} {params : Params} {x_3 : Nat} {x_4 : Nat} {i_2 : Nat} {inputs : mxxMat1 × mxxMat1 × mxxMat1 × mxxMat1 × mxxMat1 × mxxMat1 × mxxMat1 × mxxMat1 × Unit} {outputs : mxxMat2 × mxxMat2 × Unit} {L : MxxRuntime.RegularLayout modulus_0}
    (hL : backend.regularLayout modulus_0 8 = some L) (hm : 1 * L.digitCount = 25)
    (h : scope_511 backend model params x_3 x_4 i_2 inputs outputs) :
    ∀ t : Fin 2, RefreshTopProof.Gen.castRow
        (![outputs.1, outputs.2.1] t : Mxx.Primitives.ExactMatrix modulus_0 8 (1 * 1) ((25 + 25) * 1)) =
      RefreshTopProof.Gen.placeCol (25 + 25) i_2
        (LHProof.laneAt (LHProof.decOf L hm) (![inputs.1, inputs.2.2.2.2.2.2.1] t) (![inputs.2.2.2.1, inputs.2.2.2.2.2.2.2.1] t)
          ![inputs.2.1, inputs.2.2.1] ![inputs.2.2.2.2.1, inputs.2.2.2.2.2.1] i_2) := by
  obtain ⟨w_4_0, w_6_0, w_7_0, w_8_0, w_9_0, w_13_0, w_15_0, w_16_0, w_17_0, w_18_0, w_21_0, w_27_0, hc0, hc1⟩ := h

  have hj : i_2 < 25 + 25 := by
    have := hc0.2.1
    simp only [Int.ofNat_eq_natCast] at this
    omega
  have hout := hc1.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  subst hout
  exact LHProof.lane2' (q := modulus_0) (n := 8) (m := 25) (c := 25) (by norm_num) hL hm
    (by norm_num) (by norm_num [modulus_0]) hj hc0.2.2.2.2.2.2.2.2.2.2.2.1 hc0.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1 hc0.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1 hc0.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1 hc0.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1 hc1.2.2.2.1 hc1.2.2.2.2.2.2.2.2.2.2.2.2.1 hc1.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1 hc1.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1 hc1.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
    (fun t ↦ by fin_cases t <;> first | exact hc1.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1 | exact hc1.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1)
/-- The column-action lane `scope_512`. -/
theorem scope_512.lane {backend : MxxRuntime.BackendContext} {model : MxxRuntime.HashModel} {params : Params} {x_3 : Nat} {x_4 : Nat} {i_2 : Nat} {inputs : mxxMat1 × mxxMat1 × mxxMat1 × mxxMat1 × mxxMat1 × mxxMat1 × mxxMat1 × mxxMat1 × Unit} {outputs : mxxMat2 × mxxMat2 × Unit} {L : MxxRuntime.RegularLayout modulus_0}
    (hL : backend.regularLayout modulus_0 8 = some L) (hm : 1 * L.digitCount = 25)
    (h : scope_512 backend model params x_3 x_4 i_2 inputs outputs) :
    ∀ t : Fin 2, RefreshTopProof.Gen.castRow
        (![outputs.1, outputs.2.1] t : Mxx.Primitives.ExactMatrix modulus_0 8 (1 * 1) ((25 + 25) * 1)) =
      RefreshTopProof.Gen.placeCol (25 + 25) i_2
        (LHProof.laneAt (LHProof.decOf L hm) (![inputs.1, inputs.2.2.2.2.2.2.1] t) (![inputs.2.2.2.1, inputs.2.2.2.2.2.2.2.1] t)
          ![inputs.2.1, inputs.2.2.1] ![inputs.2.2.2.2.1, inputs.2.2.2.2.2.1] i_2) := by
  obtain ⟨w_4_0, w_6_0, w_7_0, w_8_0, w_9_0, w_13_0, w_15_0, w_16_0, w_17_0, w_18_0, w_21_0, w_27_0, hc0, hc1⟩ := h

  have hj : i_2 < 25 + 25 := by
    have := hc0.2.1
    simp only [Int.ofNat_eq_natCast] at this
    omega
  have hout := hc1.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  subst hout
  exact LHProof.lane2' (q := modulus_0) (n := 8) (m := 25) (c := 25) (by norm_num) hL hm
    (by norm_num) (by norm_num [modulus_0]) hj hc0.2.2.2.2.2.2.2.2.2.2.2.1 hc0.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1 hc0.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1 hc0.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1 hc0.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1 hc1.2.2.2.1 hc1.2.2.2.2.2.2.2.2.2.2.2.2.1 hc1.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1 hc1.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1 hc1.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
    (fun t ↦ by fin_cases t <;> first | exact hc1.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1 | exact hc1.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1)

end Stage_obfuscate
