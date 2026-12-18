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
/-- The column-action lane `scope_513`. -/
theorem scope_513.lane {backend : MxxRuntime.BackendContext} {model : MxxRuntime.HashModel} {params : Params} {x_3 : Nat} {x_4 : Nat} {i_2 : Nat} {inputs : mxxMat1 × mxxMat1 × mxxMat1 × mxxMat1 × mxxMat1 × mxxMat1 × mxxMat1 × mxxMat1 × Unit} {outputs : mxxMat2 × mxxMat2 × Unit} {L : MxxRuntime.RegularLayout modulus_0}
    (hL : backend.regularLayout modulus_0 8 = some L) (hm : 1 * L.digitCount = 25)
    (h : scope_513 backend model params x_3 x_4 i_2 inputs outputs) :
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
/-- The column-action lane `scope_514`. -/
theorem scope_514.lane {backend : MxxRuntime.BackendContext} {model : MxxRuntime.HashModel} {params : Params} {x_3 : Nat} {x_4 : Nat} {i_2 : Nat} {inputs : mxxMat1 × mxxMat1 × mxxMat1 × mxxMat1 × mxxMat1 × mxxMat1 × mxxMat1 × mxxMat1 × Unit} {outputs : mxxMat2 × mxxMat2 × Unit} {L : MxxRuntime.RegularLayout modulus_0}
    (hL : backend.regularLayout modulus_0 8 = some L) (hm : 1 * L.digitCount = 25)
    (h : scope_514 backend model params x_3 x_4 i_2 inputs outputs) :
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
/-- The column-action lane `scope_515`. -/
theorem scope_515.lane {backend : MxxRuntime.BackendContext} {model : MxxRuntime.HashModel} {params : Params} {x_3 : Nat} {x_4 : Nat} {i_2 : Nat} {inputs : mxxMat1 × mxxMat1 × mxxMat1 × mxxMat1 × mxxMat1 × mxxMat1 × mxxMat1 × mxxMat1 × Unit} {outputs : mxxMat2 × mxxMat2 × Unit} {L : MxxRuntime.RegularLayout modulus_0}
    (hL : backend.regularLayout modulus_0 8 = some L) (hm : 1 * L.digitCount = 25)
    (h : scope_515 backend model params x_3 x_4 i_2 inputs outputs) :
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
/-- The column-action lane `scope_516`. -/
theorem scope_516.lane {backend : MxxRuntime.BackendContext} {model : MxxRuntime.HashModel} {params : Params} {x_3 : Nat} {x_4 : Nat} {i_2 : Nat} {inputs : mxxMat1 × mxxMat1 × mxxMat1 × mxxMat1 × mxxMat1 × mxxMat1 × mxxMat1 × mxxMat1 × Unit} {outputs : mxxMat2 × mxxMat2 × Unit} {L : MxxRuntime.RegularLayout modulus_0}
    (hL : backend.regularLayout modulus_0 8 = some L) (hm : 1 * L.digitCount = 25)
    (h : scope_516 backend model params x_3 x_4 i_2 inputs outputs) :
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
/-- The column-action lane `scope_517`. -/
theorem scope_517.lane {backend : MxxRuntime.BackendContext} {model : MxxRuntime.HashModel} {params : Params} {x_3 : Nat} {x_4 : Nat} {i_2 : Nat} {inputs : mxxMat1 × mxxMat1 × mxxMat1 × mxxMat1 × mxxMat1 × mxxMat1 × mxxMat1 × mxxMat1 × Unit} {outputs : mxxMat2 × mxxMat2 × Unit} {L : MxxRuntime.RegularLayout modulus_0}
    (hL : backend.regularLayout modulus_0 8 = some L) (hm : 1 * L.digitCount = 25)
    (h : scope_517 backend model params x_3 x_4 i_2 inputs outputs) :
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
/-- The column-action lane `scope_518`. -/
theorem scope_518.lane {backend : MxxRuntime.BackendContext} {model : MxxRuntime.HashModel} {params : Params} {x_3 : Nat} {x_4 : Nat} {i_2 : Nat} {inputs : mxxMat1 × mxxMat1 × mxxMat1 × mxxMat1 × mxxMat1 × mxxMat1 × mxxMat1 × mxxMat1 × Unit} {outputs : mxxMat2 × mxxMat2 × Unit} {L : MxxRuntime.RegularLayout modulus_0}
    (hL : backend.regularLayout modulus_0 8 = some L) (hm : 1 * L.digitCount = 25)
    (h : scope_518 backend model params x_3 x_4 i_2 inputs outputs) :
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
/-- The column-action lane `scope_519`. -/
theorem scope_519.lane {backend : MxxRuntime.BackendContext} {model : MxxRuntime.HashModel} {params : Params} {x_3 : Nat} {x_4 : Nat} {i_2 : Nat} {inputs : mxxMat1 × mxxMat1 × mxxMat1 × mxxMat1 × mxxMat1 × mxxMat1 × mxxMat1 × mxxMat1 × Unit} {outputs : mxxMat2 × mxxMat2 × Unit} {L : MxxRuntime.RegularLayout modulus_0}
    (hL : backend.regularLayout modulus_0 8 = some L) (hm : 1 * L.digitCount = 25)
    (h : scope_519 backend model params x_3 x_4 i_2 inputs outputs) :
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
/-- The column-action lane `scope_520`. -/
theorem scope_520.lane {backend : MxxRuntime.BackendContext} {model : MxxRuntime.HashModel} {params : Params} {x_3 : Nat} {x_4 : Nat} {i_2 : Nat} {inputs : mxxMat1 × mxxMat1 × mxxMat1 × mxxMat1 × mxxMat1 × mxxMat1 × mxxMat1 × mxxMat1 × Unit} {outputs : mxxMat2 × mxxMat2 × Unit} {L : MxxRuntime.RegularLayout modulus_0}
    (hL : backend.regularLayout modulus_0 8 = some L) (hm : 1 * L.digitCount = 25)
    (h : scope_520 backend model params x_3 x_4 i_2 inputs outputs) :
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
/-- The column-action lane `scope_521`. -/
theorem scope_521.lane {backend : MxxRuntime.BackendContext} {model : MxxRuntime.HashModel} {params : Params} {x_3 : Nat} {x_4 : Nat} {i_2 : Nat} {inputs : mxxMat1 × mxxMat1 × mxxMat1 × mxxMat1 × mxxMat1 × mxxMat1 × mxxMat1 × mxxMat1 × Unit} {outputs : mxxMat2 × mxxMat2 × Unit} {L : MxxRuntime.RegularLayout modulus_0}
    (hL : backend.regularLayout modulus_0 8 = some L) (hm : 1 * L.digitCount = 25)
    (h : scope_521 backend model params x_3 x_4 i_2 inputs outputs) :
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
/-- The column-action lane `scope_522`. -/
theorem scope_522.lane {backend : MxxRuntime.BackendContext} {model : MxxRuntime.HashModel} {params : Params} {x_3 : Nat} {x_4 : Nat} {i_2 : Nat} {inputs : mxxMat1 × mxxMat1 × mxxMat1 × mxxMat1 × mxxMat1 × mxxMat1 × mxxMat1 × mxxMat1 × Unit} {outputs : mxxMat2 × mxxMat2 × Unit} {L : MxxRuntime.RegularLayout modulus_0}
    (hL : backend.regularLayout modulus_0 8 = some L) (hm : 1 * L.digitCount = 25)
    (h : scope_522 backend model params x_3 x_4 i_2 inputs outputs) :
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
/-- The column-action lane `scope_523`. -/
theorem scope_523.lane {backend : MxxRuntime.BackendContext} {model : MxxRuntime.HashModel} {params : Params} {x_3 : Nat} {x_4 : Nat} {i_2 : Nat} {inputs : mxxMat1 × mxxMat1 × mxxMat1 × mxxMat1 × mxxMat1 × mxxMat1 × mxxMat1 × mxxMat1 × Unit} {outputs : mxxMat2 × mxxMat2 × Unit} {L : MxxRuntime.RegularLayout modulus_0}
    (hL : backend.regularLayout modulus_0 8 = some L) (hm : 1 * L.digitCount = 25)
    (h : scope_523 backend model params x_3 x_4 i_2 inputs outputs) :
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
/-- The column-action lane `scope_524`. -/
theorem scope_524.lane {backend : MxxRuntime.BackendContext} {model : MxxRuntime.HashModel} {params : Params} {x_3 : Nat} {x_4 : Nat} {i_2 : Nat} {inputs : mxxMat1 × mxxMat1 × mxxMat1 × mxxMat1 × mxxMat1 × mxxMat1 × mxxMat1 × mxxMat1 × Unit} {outputs : mxxMat2 × mxxMat2 × Unit} {L : MxxRuntime.RegularLayout modulus_0}
    (hL : backend.regularLayout modulus_0 8 = some L) (hm : 1 * L.digitCount = 25)
    (h : scope_524 backend model params x_3 x_4 i_2 inputs outputs) :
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
/-- The column-action lane `scope_525`. -/
theorem scope_525.lane {backend : MxxRuntime.BackendContext} {model : MxxRuntime.HashModel} {params : Params} {x_3 : Nat} {x_4 : Nat} {i_2 : Nat} {inputs : mxxMat1 × mxxMat1 × mxxMat1 × mxxMat1 × mxxMat1 × mxxMat1 × mxxMat1 × mxxMat1 × Unit} {outputs : mxxMat2 × mxxMat2 × Unit} {L : MxxRuntime.RegularLayout modulus_0}
    (hL : backend.regularLayout modulus_0 8 = some L) (hm : 1 * L.digitCount = 25)
    (h : scope_525 backend model params x_3 x_4 i_2 inputs outputs) :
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
/-- The column-action lane `scope_526`. -/
theorem scope_526.lane {backend : MxxRuntime.BackendContext} {model : MxxRuntime.HashModel} {params : Params} {x_3 : Nat} {x_4 : Nat} {i_2 : Nat} {inputs : mxxMat1 × mxxMat1 × mxxMat1 × mxxMat1 × mxxMat1 × mxxMat1 × mxxMat1 × mxxMat1 × Unit} {outputs : mxxMat2 × mxxMat2 × Unit} {L : MxxRuntime.RegularLayout modulus_0}
    (hL : backend.regularLayout modulus_0 8 = some L) (hm : 1 * L.digitCount = 25)
    (h : scope_526 backend model params x_3 x_4 i_2 inputs outputs) :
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
/-- The column-action lane `scope_527`. -/
theorem scope_527.lane {backend : MxxRuntime.BackendContext} {model : MxxRuntime.HashModel} {params : Params} {x_3 : Nat} {x_4 : Nat} {i_2 : Nat} {inputs : mxxMat1 × mxxMat1 × mxxMat1 × mxxMat1 × mxxMat1 × mxxMat1 × mxxMat1 × mxxMat1 × Unit} {outputs : mxxMat2 × mxxMat2 × Unit} {L : MxxRuntime.RegularLayout modulus_0}
    (hL : backend.regularLayout modulus_0 8 = some L) (hm : 1 * L.digitCount = 25)
    (h : scope_527 backend model params x_3 x_4 i_2 inputs outputs) :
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
/-- The column-action lane `scope_528`. -/
theorem scope_528.lane {backend : MxxRuntime.BackendContext} {model : MxxRuntime.HashModel} {params : Params} {x_3 : Nat} {x_4 : Nat} {i_2 : Nat} {inputs : mxxMat1 × mxxMat1 × mxxMat1 × mxxMat1 × mxxMat1 × mxxMat1 × mxxMat1 × mxxMat1 × Unit} {outputs : mxxMat2 × mxxMat2 × Unit} {L : MxxRuntime.RegularLayout modulus_0}
    (hL : backend.regularLayout modulus_0 8 = some L) (hm : 1 * L.digitCount = 25)
    (h : scope_528 backend model params x_3 x_4 i_2 inputs outputs) :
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
/-- The column-action lane `scope_529`. -/
theorem scope_529.lane {backend : MxxRuntime.BackendContext} {model : MxxRuntime.HashModel} {params : Params} {x_3 : Nat} {x_4 : Nat} {i_2 : Nat} {inputs : mxxMat1 × mxxMat1 × mxxMat1 × mxxMat1 × mxxMat1 × mxxMat1 × mxxMat1 × mxxMat1 × Unit} {outputs : mxxMat2 × mxxMat2 × Unit} {L : MxxRuntime.RegularLayout modulus_0}
    (hL : backend.regularLayout modulus_0 8 = some L) (hm : 1 * L.digitCount = 25)
    (h : scope_529 backend model params x_3 x_4 i_2 inputs outputs) :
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
/-- The column-action lane `scope_530`. -/
theorem scope_530.lane {backend : MxxRuntime.BackendContext} {model : MxxRuntime.HashModel} {params : Params} {x_3 : Nat} {x_4 : Nat} {i_2 : Nat} {inputs : mxxMat1 × mxxMat1 × mxxMat1 × mxxMat1 × mxxMat1 × mxxMat1 × mxxMat1 × mxxMat1 × Unit} {outputs : mxxMat2 × mxxMat2 × Unit} {L : MxxRuntime.RegularLayout modulus_0}
    (hL : backend.regularLayout modulus_0 8 = some L) (hm : 1 * L.digitCount = 25)
    (h : scope_530 backend model params x_3 x_4 i_2 inputs outputs) :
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
/-- The column-action lane `scope_531`. -/
theorem scope_531.lane {backend : MxxRuntime.BackendContext} {model : MxxRuntime.HashModel} {params : Params} {x_3 : Nat} {x_4 : Nat} {i_2 : Nat} {inputs : mxxMat1 × mxxMat1 × mxxMat1 × mxxMat1 × mxxMat1 × mxxMat1 × mxxMat1 × mxxMat1 × Unit} {outputs : mxxMat2 × mxxMat2 × Unit} {L : MxxRuntime.RegularLayout modulus_0}
    (hL : backend.regularLayout modulus_0 8 = some L) (hm : 1 * L.digitCount = 25)
    (h : scope_531 backend model params x_3 x_4 i_2 inputs outputs) :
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
/-- The column-action lane `scope_532`. -/
theorem scope_532.lane {backend : MxxRuntime.BackendContext} {model : MxxRuntime.HashModel} {params : Params} {x_3 : Nat} {x_4 : Nat} {i_2 : Nat} {inputs : mxxMat1 × mxxMat1 × mxxMat1 × mxxMat1 × mxxMat1 × mxxMat1 × mxxMat1 × mxxMat1 × Unit} {outputs : mxxMat2 × mxxMat2 × Unit} {L : MxxRuntime.RegularLayout modulus_0}
    (hL : backend.regularLayout modulus_0 8 = some L) (hm : 1 * L.digitCount = 25)
    (h : scope_532 backend model params x_3 x_4 i_2 inputs outputs) :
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
/-- The column-action lane `scope_533`. -/
theorem scope_533.lane {backend : MxxRuntime.BackendContext} {model : MxxRuntime.HashModel} {params : Params} {x_3 : Nat} {x_4 : Nat} {i_2 : Nat} {inputs : mxxMat1 × mxxMat1 × mxxMat1 × mxxMat1 × mxxMat1 × mxxMat1 × mxxMat1 × mxxMat1 × Unit} {outputs : mxxMat2 × mxxMat2 × Unit} {L : MxxRuntime.RegularLayout modulus_0}
    (hL : backend.regularLayout modulus_0 8 = some L) (hm : 1 * L.digitCount = 25)
    (h : scope_533 backend model params x_3 x_4 i_2 inputs outputs) :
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
/-- The column-action lane `scope_534`. -/
theorem scope_534.lane {backend : MxxRuntime.BackendContext} {model : MxxRuntime.HashModel} {params : Params} {x_3 : Nat} {x_4 : Nat} {i_2 : Nat} {inputs : mxxMat1 × mxxMat1 × mxxMat1 × mxxMat1 × mxxMat1 × mxxMat1 × mxxMat1 × mxxMat1 × Unit} {outputs : mxxMat2 × mxxMat2 × Unit} {L : MxxRuntime.RegularLayout modulus_0}
    (hL : backend.regularLayout modulus_0 8 = some L) (hm : 1 * L.digitCount = 25)
    (h : scope_534 backend model params x_3 x_4 i_2 inputs outputs) :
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
/-- The column-action lane `scope_535`. -/
theorem scope_535.lane {backend : MxxRuntime.BackendContext} {model : MxxRuntime.HashModel} {params : Params} {x_3 : Nat} {x_4 : Nat} {i_2 : Nat} {inputs : mxxMat1 × mxxMat1 × mxxMat1 × mxxMat1 × mxxMat1 × mxxMat1 × mxxMat1 × mxxMat1 × Unit} {outputs : mxxMat2 × mxxMat2 × Unit} {L : MxxRuntime.RegularLayout modulus_0}
    (hL : backend.regularLayout modulus_0 8 = some L) (hm : 1 * L.digitCount = 25)
    (h : scope_535 backend model params x_3 x_4 i_2 inputs outputs) :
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
/-- The column-action lane `scope_536`. -/
theorem scope_536.lane {backend : MxxRuntime.BackendContext} {model : MxxRuntime.HashModel} {params : Params} {x_3 : Nat} {x_4 : Nat} {i_2 : Nat} {inputs : mxxMat1 × mxxMat1 × mxxMat1 × mxxMat1 × mxxMat1 × mxxMat1 × mxxMat1 × mxxMat1 × Unit} {outputs : mxxMat2 × mxxMat2 × Unit} {L : MxxRuntime.RegularLayout modulus_0}
    (hL : backend.regularLayout modulus_0 8 = some L) (hm : 1 * L.digitCount = 25)
    (h : scope_536 backend model params x_3 x_4 i_2 inputs outputs) :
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
/-- The column-action lane `scope_537`. -/
theorem scope_537.lane {backend : MxxRuntime.BackendContext} {model : MxxRuntime.HashModel} {params : Params} {x_3 : Nat} {x_4 : Nat} {i_2 : Nat} {inputs : mxxMat1 × mxxMat1 × mxxMat1 × mxxMat1 × mxxMat1 × mxxMat1 × mxxMat1 × mxxMat1 × Unit} {outputs : mxxMat2 × mxxMat2 × Unit} {L : MxxRuntime.RegularLayout modulus_0}
    (hL : backend.regularLayout modulus_0 8 = some L) (hm : 1 * L.digitCount = 25)
    (h : scope_537 backend model params x_3 x_4 i_2 inputs outputs) :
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
/-- The column-action lane `scope_538`. -/
theorem scope_538.lane {backend : MxxRuntime.BackendContext} {model : MxxRuntime.HashModel} {params : Params} {x_3 : Nat} {x_4 : Nat} {i_2 : Nat} {inputs : mxxMat1 × mxxMat1 × mxxMat1 × mxxMat1 × mxxMat1 × mxxMat1 × mxxMat1 × mxxMat1 × Unit} {outputs : mxxMat2 × mxxMat2 × Unit} {L : MxxRuntime.RegularLayout modulus_0}
    (hL : backend.regularLayout modulus_0 8 = some L) (hm : 1 * L.digitCount = 25)
    (h : scope_538 backend model params x_3 x_4 i_2 inputs outputs) :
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
/-- The column-action lane `scope_539`. -/
theorem scope_539.lane {backend : MxxRuntime.BackendContext} {model : MxxRuntime.HashModel} {params : Params} {x_3 : Nat} {x_4 : Nat} {i_2 : Nat} {inputs : mxxMat1 × mxxMat1 × mxxMat1 × mxxMat1 × mxxMat1 × mxxMat1 × mxxMat1 × mxxMat1 × Unit} {outputs : mxxMat2 × mxxMat2 × Unit} {L : MxxRuntime.RegularLayout modulus_0}
    (hL : backend.regularLayout modulus_0 8 = some L) (hm : 1 * L.digitCount = 25)
    (h : scope_539 backend model params x_3 x_4 i_2 inputs outputs) :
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
/-- The column-action lane `scope_540`. -/
theorem scope_540.lane {backend : MxxRuntime.BackendContext} {model : MxxRuntime.HashModel} {params : Params} {x_3 : Nat} {x_4 : Nat} {i_2 : Nat} {inputs : mxxMat1 × mxxMat1 × mxxMat1 × mxxMat1 × mxxMat1 × mxxMat1 × mxxMat1 × mxxMat1 × Unit} {outputs : mxxMat2 × mxxMat2 × Unit} {L : MxxRuntime.RegularLayout modulus_0}
    (hL : backend.regularLayout modulus_0 8 = some L) (hm : 1 * L.digitCount = 25)
    (h : scope_540 backend model params x_3 x_4 i_2 inputs outputs) :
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
/-- The column-action lane `scope_541`. -/
theorem scope_541.lane {backend : MxxRuntime.BackendContext} {model : MxxRuntime.HashModel} {params : Params} {x_3 : Nat} {x_4 : Nat} {i_2 : Nat} {inputs : mxxMat1 × mxxMat1 × mxxMat1 × mxxMat1 × mxxMat1 × mxxMat1 × mxxMat1 × mxxMat1 × Unit} {outputs : mxxMat2 × mxxMat2 × Unit} {L : MxxRuntime.RegularLayout modulus_0}
    (hL : backend.regularLayout modulus_0 8 = some L) (hm : 1 * L.digitCount = 25)
    (h : scope_541 backend model params x_3 x_4 i_2 inputs outputs) :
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
/-- The column-action lane `scope_542`. -/
theorem scope_542.lane {backend : MxxRuntime.BackendContext} {model : MxxRuntime.HashModel} {params : Params} {x_3 : Nat} {x_4 : Nat} {i_2 : Nat} {inputs : mxxMat1 × mxxMat1 × mxxMat1 × mxxMat1 × mxxMat1 × mxxMat1 × mxxMat1 × mxxMat1 × Unit} {outputs : mxxMat2 × mxxMat2 × Unit} {L : MxxRuntime.RegularLayout modulus_0}
    (hL : backend.regularLayout modulus_0 8 = some L) (hm : 1 * L.digitCount = 25)
    (h : scope_542 backend model params x_3 x_4 i_2 inputs outputs) :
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
