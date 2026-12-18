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
/-- The column-action lane `scope_453`. -/
theorem scope_453.lane {backend : MxxRuntime.BackendContext} {model : MxxRuntime.HashModel} {params : Params} {x_3 : Nat} {x_4 : Nat} {i_2 : Nat} {inputs : mxxMat1 × mxxMat1 × mxxMat1 × mxxMat1 × mxxMat1 × mxxMat1 × mxxMat1 × mxxMat1 × Unit} {outputs : mxxMat2 × mxxMat2 × Unit} {L : MxxRuntime.RegularLayout modulus_0}
    (hL : backend.regularLayout modulus_0 8 = some L) (hm : 1 * L.digitCount = 25)
    (h : scope_453 backend model params x_3 x_4 i_2 inputs outputs) :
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
/-- The column-action lane `scope_454`. -/
theorem scope_454.lane {backend : MxxRuntime.BackendContext} {model : MxxRuntime.HashModel} {params : Params} {x_3 : Nat} {x_4 : Nat} {i_2 : Nat} {inputs : mxxMat1 × mxxMat1 × mxxMat1 × mxxMat1 × mxxMat1 × mxxMat1 × mxxMat1 × mxxMat1 × Unit} {outputs : mxxMat2 × mxxMat2 × Unit} {L : MxxRuntime.RegularLayout modulus_0}
    (hL : backend.regularLayout modulus_0 8 = some L) (hm : 1 * L.digitCount = 25)
    (h : scope_454 backend model params x_3 x_4 i_2 inputs outputs) :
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
/-- The column-action lane `scope_455`. -/
theorem scope_455.lane {backend : MxxRuntime.BackendContext} {model : MxxRuntime.HashModel} {params : Params} {x_3 : Nat} {x_4 : Nat} {i_2 : Nat} {inputs : mxxMat1 × mxxMat1 × mxxMat1 × mxxMat1 × mxxMat1 × mxxMat1 × mxxMat1 × mxxMat1 × Unit} {outputs : mxxMat2 × mxxMat2 × Unit} {L : MxxRuntime.RegularLayout modulus_0}
    (hL : backend.regularLayout modulus_0 8 = some L) (hm : 1 * L.digitCount = 25)
    (h : scope_455 backend model params x_3 x_4 i_2 inputs outputs) :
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
/-- The column-action lane `scope_456`. -/
theorem scope_456.lane {backend : MxxRuntime.BackendContext} {model : MxxRuntime.HashModel} {params : Params} {x_3 : Nat} {x_4 : Nat} {i_2 : Nat} {inputs : mxxMat1 × mxxMat1 × mxxMat1 × mxxMat1 × mxxMat1 × mxxMat1 × mxxMat1 × mxxMat1 × Unit} {outputs : mxxMat2 × mxxMat2 × Unit} {L : MxxRuntime.RegularLayout modulus_0}
    (hL : backend.regularLayout modulus_0 8 = some L) (hm : 1 * L.digitCount = 25)
    (h : scope_456 backend model params x_3 x_4 i_2 inputs outputs) :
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
/-- The column-action lane `scope_457`. -/
theorem scope_457.lane {backend : MxxRuntime.BackendContext} {model : MxxRuntime.HashModel} {params : Params} {x_3 : Nat} {x_4 : Nat} {i_2 : Nat} {inputs : mxxMat1 × mxxMat1 × mxxMat1 × mxxMat1 × mxxMat1 × mxxMat1 × mxxMat1 × mxxMat1 × Unit} {outputs : mxxMat2 × mxxMat2 × Unit} {L : MxxRuntime.RegularLayout modulus_0}
    (hL : backend.regularLayout modulus_0 8 = some L) (hm : 1 * L.digitCount = 25)
    (h : scope_457 backend model params x_3 x_4 i_2 inputs outputs) :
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
/-- The column-action lane `scope_458`. -/
theorem scope_458.lane {backend : MxxRuntime.BackendContext} {model : MxxRuntime.HashModel} {params : Params} {x_3 : Nat} {x_4 : Nat} {i_2 : Nat} {inputs : mxxMat1 × mxxMat1 × mxxMat1 × mxxMat1 × mxxMat1 × mxxMat1 × mxxMat1 × mxxMat1 × Unit} {outputs : mxxMat2 × mxxMat2 × Unit} {L : MxxRuntime.RegularLayout modulus_0}
    (hL : backend.regularLayout modulus_0 8 = some L) (hm : 1 * L.digitCount = 25)
    (h : scope_458 backend model params x_3 x_4 i_2 inputs outputs) :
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
/-- The column-action lane `scope_459`. -/
theorem scope_459.lane {backend : MxxRuntime.BackendContext} {model : MxxRuntime.HashModel} {params : Params} {x_3 : Nat} {x_4 : Nat} {i_2 : Nat} {inputs : mxxMat1 × mxxMat1 × mxxMat1 × mxxMat1 × mxxMat1 × mxxMat1 × mxxMat1 × mxxMat1 × Unit} {outputs : mxxMat2 × mxxMat2 × Unit} {L : MxxRuntime.RegularLayout modulus_0}
    (hL : backend.regularLayout modulus_0 8 = some L) (hm : 1 * L.digitCount = 25)
    (h : scope_459 backend model params x_3 x_4 i_2 inputs outputs) :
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
/-- The column-action lane `scope_460`. -/
theorem scope_460.lane {backend : MxxRuntime.BackendContext} {model : MxxRuntime.HashModel} {params : Params} {x_3 : Nat} {x_4 : Nat} {i_2 : Nat} {inputs : mxxMat1 × mxxMat1 × mxxMat1 × mxxMat1 × mxxMat1 × mxxMat1 × mxxMat1 × mxxMat1 × Unit} {outputs : mxxMat2 × mxxMat2 × Unit} {L : MxxRuntime.RegularLayout modulus_0}
    (hL : backend.regularLayout modulus_0 8 = some L) (hm : 1 * L.digitCount = 25)
    (h : scope_460 backend model params x_3 x_4 i_2 inputs outputs) :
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
/-- The column-action lane `scope_461`. -/
theorem scope_461.lane {backend : MxxRuntime.BackendContext} {model : MxxRuntime.HashModel} {params : Params} {x_3 : Nat} {x_4 : Nat} {i_2 : Nat} {inputs : mxxMat1 × mxxMat1 × mxxMat1 × mxxMat1 × mxxMat1 × mxxMat1 × mxxMat1 × mxxMat1 × Unit} {outputs : mxxMat2 × mxxMat2 × Unit} {L : MxxRuntime.RegularLayout modulus_0}
    (hL : backend.regularLayout modulus_0 8 = some L) (hm : 1 * L.digitCount = 25)
    (h : scope_461 backend model params x_3 x_4 i_2 inputs outputs) :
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
/-- The column-action lane `scope_462`. -/
theorem scope_462.lane {backend : MxxRuntime.BackendContext} {model : MxxRuntime.HashModel} {params : Params} {x_3 : Nat} {x_4 : Nat} {i_2 : Nat} {inputs : mxxMat1 × mxxMat1 × mxxMat1 × mxxMat1 × mxxMat1 × mxxMat1 × mxxMat1 × mxxMat1 × Unit} {outputs : mxxMat2 × mxxMat2 × Unit} {L : MxxRuntime.RegularLayout modulus_0}
    (hL : backend.regularLayout modulus_0 8 = some L) (hm : 1 * L.digitCount = 25)
    (h : scope_462 backend model params x_3 x_4 i_2 inputs outputs) :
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
/-- The column-action lane `scope_463`. -/
theorem scope_463.lane {backend : MxxRuntime.BackendContext} {model : MxxRuntime.HashModel} {params : Params} {x_3 : Nat} {x_4 : Nat} {i_2 : Nat} {inputs : mxxMat1 × mxxMat1 × mxxMat1 × mxxMat1 × mxxMat1 × mxxMat1 × mxxMat1 × mxxMat1 × Unit} {outputs : mxxMat2 × mxxMat2 × Unit} {L : MxxRuntime.RegularLayout modulus_0}
    (hL : backend.regularLayout modulus_0 8 = some L) (hm : 1 * L.digitCount = 25)
    (h : scope_463 backend model params x_3 x_4 i_2 inputs outputs) :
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
/-- The column-action lane `scope_464`. -/
theorem scope_464.lane {backend : MxxRuntime.BackendContext} {model : MxxRuntime.HashModel} {params : Params} {x_3 : Nat} {x_4 : Nat} {i_2 : Nat} {inputs : mxxMat1 × mxxMat1 × mxxMat1 × mxxMat1 × mxxMat1 × mxxMat1 × mxxMat1 × mxxMat1 × Unit} {outputs : mxxMat2 × mxxMat2 × Unit} {L : MxxRuntime.RegularLayout modulus_0}
    (hL : backend.regularLayout modulus_0 8 = some L) (hm : 1 * L.digitCount = 25)
    (h : scope_464 backend model params x_3 x_4 i_2 inputs outputs) :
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
/-- The column-action lane `scope_465`. -/
theorem scope_465.lane {backend : MxxRuntime.BackendContext} {model : MxxRuntime.HashModel} {params : Params} {x_3 : Nat} {x_4 : Nat} {i_2 : Nat} {inputs : mxxMat1 × mxxMat1 × mxxMat1 × mxxMat1 × mxxMat1 × mxxMat1 × mxxMat1 × mxxMat1 × Unit} {outputs : mxxMat2 × mxxMat2 × Unit} {L : MxxRuntime.RegularLayout modulus_0}
    (hL : backend.regularLayout modulus_0 8 = some L) (hm : 1 * L.digitCount = 25)
    (h : scope_465 backend model params x_3 x_4 i_2 inputs outputs) :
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
/-- The column-action lane `scope_466`. -/
theorem scope_466.lane {backend : MxxRuntime.BackendContext} {model : MxxRuntime.HashModel} {params : Params} {x_3 : Nat} {x_4 : Nat} {i_2 : Nat} {inputs : mxxMat1 × mxxMat1 × mxxMat1 × mxxMat1 × mxxMat1 × mxxMat1 × mxxMat1 × mxxMat1 × Unit} {outputs : mxxMat2 × mxxMat2 × Unit} {L : MxxRuntime.RegularLayout modulus_0}
    (hL : backend.regularLayout modulus_0 8 = some L) (hm : 1 * L.digitCount = 25)
    (h : scope_466 backend model params x_3 x_4 i_2 inputs outputs) :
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
/-- The column-action lane `scope_467`. -/
theorem scope_467.lane {backend : MxxRuntime.BackendContext} {model : MxxRuntime.HashModel} {params : Params} {x_3 : Nat} {x_4 : Nat} {i_2 : Nat} {inputs : mxxMat1 × mxxMat1 × mxxMat1 × mxxMat1 × mxxMat1 × mxxMat1 × mxxMat1 × mxxMat1 × Unit} {outputs : mxxMat2 × mxxMat2 × Unit} {L : MxxRuntime.RegularLayout modulus_0}
    (hL : backend.regularLayout modulus_0 8 = some L) (hm : 1 * L.digitCount = 25)
    (h : scope_467 backend model params x_3 x_4 i_2 inputs outputs) :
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
/-- The column-action lane `scope_468`. -/
theorem scope_468.lane {backend : MxxRuntime.BackendContext} {model : MxxRuntime.HashModel} {params : Params} {x_3 : Nat} {x_4 : Nat} {i_2 : Nat} {inputs : mxxMat1 × mxxMat1 × mxxMat1 × mxxMat1 × mxxMat1 × mxxMat1 × mxxMat1 × mxxMat1 × Unit} {outputs : mxxMat2 × mxxMat2 × Unit} {L : MxxRuntime.RegularLayout modulus_0}
    (hL : backend.regularLayout modulus_0 8 = some L) (hm : 1 * L.digitCount = 25)
    (h : scope_468 backend model params x_3 x_4 i_2 inputs outputs) :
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
/-- The column-action lane `scope_469`. -/
theorem scope_469.lane {backend : MxxRuntime.BackendContext} {model : MxxRuntime.HashModel} {params : Params} {x_3 : Nat} {x_4 : Nat} {i_2 : Nat} {inputs : mxxMat1 × mxxMat1 × mxxMat1 × mxxMat1 × mxxMat1 × mxxMat1 × mxxMat1 × mxxMat1 × Unit} {outputs : mxxMat2 × mxxMat2 × Unit} {L : MxxRuntime.RegularLayout modulus_0}
    (hL : backend.regularLayout modulus_0 8 = some L) (hm : 1 * L.digitCount = 25)
    (h : scope_469 backend model params x_3 x_4 i_2 inputs outputs) :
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
/-- The column-action lane `scope_470`. -/
theorem scope_470.lane {backend : MxxRuntime.BackendContext} {model : MxxRuntime.HashModel} {params : Params} {x_3 : Nat} {x_4 : Nat} {i_2 : Nat} {inputs : mxxMat1 × mxxMat1 × mxxMat1 × mxxMat1 × mxxMat1 × mxxMat1 × mxxMat1 × mxxMat1 × Unit} {outputs : mxxMat2 × mxxMat2 × Unit} {L : MxxRuntime.RegularLayout modulus_0}
    (hL : backend.regularLayout modulus_0 8 = some L) (hm : 1 * L.digitCount = 25)
    (h : scope_470 backend model params x_3 x_4 i_2 inputs outputs) :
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
/-- The column-action lane `scope_471`. -/
theorem scope_471.lane {backend : MxxRuntime.BackendContext} {model : MxxRuntime.HashModel} {params : Params} {x_3 : Nat} {x_4 : Nat} {i_2 : Nat} {inputs : mxxMat1 × mxxMat1 × mxxMat1 × mxxMat1 × mxxMat1 × mxxMat1 × mxxMat1 × mxxMat1 × Unit} {outputs : mxxMat2 × mxxMat2 × Unit} {L : MxxRuntime.RegularLayout modulus_0}
    (hL : backend.regularLayout modulus_0 8 = some L) (hm : 1 * L.digitCount = 25)
    (h : scope_471 backend model params x_3 x_4 i_2 inputs outputs) :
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
/-- The column-action lane `scope_472`. -/
theorem scope_472.lane {backend : MxxRuntime.BackendContext} {model : MxxRuntime.HashModel} {params : Params} {x_3 : Nat} {x_4 : Nat} {i_2 : Nat} {inputs : mxxMat1 × mxxMat1 × mxxMat1 × mxxMat1 × mxxMat1 × mxxMat1 × mxxMat1 × mxxMat1 × Unit} {outputs : mxxMat2 × mxxMat2 × Unit} {L : MxxRuntime.RegularLayout modulus_0}
    (hL : backend.regularLayout modulus_0 8 = some L) (hm : 1 * L.digitCount = 25)
    (h : scope_472 backend model params x_3 x_4 i_2 inputs outputs) :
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
/-- The column-action lane `scope_473`. -/
theorem scope_473.lane {backend : MxxRuntime.BackendContext} {model : MxxRuntime.HashModel} {params : Params} {x_3 : Nat} {x_4 : Nat} {i_2 : Nat} {inputs : mxxMat1 × mxxMat1 × mxxMat1 × mxxMat1 × mxxMat1 × mxxMat1 × mxxMat1 × mxxMat1 × Unit} {outputs : mxxMat2 × mxxMat2 × Unit} {L : MxxRuntime.RegularLayout modulus_0}
    (hL : backend.regularLayout modulus_0 8 = some L) (hm : 1 * L.digitCount = 25)
    (h : scope_473 backend model params x_3 x_4 i_2 inputs outputs) :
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
/-- The column-action lane `scope_474`. -/
theorem scope_474.lane {backend : MxxRuntime.BackendContext} {model : MxxRuntime.HashModel} {params : Params} {x_3 : Nat} {x_4 : Nat} {i_2 : Nat} {inputs : mxxMat1 × mxxMat1 × mxxMat1 × mxxMat1 × mxxMat1 × mxxMat1 × mxxMat1 × mxxMat1 × Unit} {outputs : mxxMat2 × mxxMat2 × Unit} {L : MxxRuntime.RegularLayout modulus_0}
    (hL : backend.regularLayout modulus_0 8 = some L) (hm : 1 * L.digitCount = 25)
    (h : scope_474 backend model params x_3 x_4 i_2 inputs outputs) :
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
/-- The column-action lane `scope_475`. -/
theorem scope_475.lane {backend : MxxRuntime.BackendContext} {model : MxxRuntime.HashModel} {params : Params} {x_3 : Nat} {x_4 : Nat} {i_2 : Nat} {inputs : mxxMat1 × mxxMat1 × mxxMat1 × mxxMat1 × mxxMat1 × mxxMat1 × mxxMat1 × mxxMat1 × Unit} {outputs : mxxMat2 × mxxMat2 × Unit} {L : MxxRuntime.RegularLayout modulus_0}
    (hL : backend.regularLayout modulus_0 8 = some L) (hm : 1 * L.digitCount = 25)
    (h : scope_475 backend model params x_3 x_4 i_2 inputs outputs) :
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
/-- The column-action lane `scope_476`. -/
theorem scope_476.lane {backend : MxxRuntime.BackendContext} {model : MxxRuntime.HashModel} {params : Params} {x_3 : Nat} {x_4 : Nat} {i_2 : Nat} {inputs : mxxMat1 × mxxMat1 × mxxMat1 × mxxMat1 × mxxMat1 × mxxMat1 × mxxMat1 × mxxMat1 × Unit} {outputs : mxxMat2 × mxxMat2 × Unit} {L : MxxRuntime.RegularLayout modulus_0}
    (hL : backend.regularLayout modulus_0 8 = some L) (hm : 1 * L.digitCount = 25)
    (h : scope_476 backend model params x_3 x_4 i_2 inputs outputs) :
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
/-- The column-action lane `scope_477`. -/
theorem scope_477.lane {backend : MxxRuntime.BackendContext} {model : MxxRuntime.HashModel} {params : Params} {x_3 : Nat} {x_4 : Nat} {i_2 : Nat} {inputs : mxxMat1 × mxxMat1 × mxxMat1 × mxxMat1 × mxxMat1 × mxxMat1 × mxxMat1 × mxxMat1 × Unit} {outputs : mxxMat2 × mxxMat2 × Unit} {L : MxxRuntime.RegularLayout modulus_0}
    (hL : backend.regularLayout modulus_0 8 = some L) (hm : 1 * L.digitCount = 25)
    (h : scope_477 backend model params x_3 x_4 i_2 inputs outputs) :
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
/-- The column-action lane `scope_478`. -/
theorem scope_478.lane {backend : MxxRuntime.BackendContext} {model : MxxRuntime.HashModel} {params : Params} {x_3 : Nat} {x_4 : Nat} {i_2 : Nat} {inputs : mxxMat1 × mxxMat1 × mxxMat1 × mxxMat1 × mxxMat1 × mxxMat1 × mxxMat1 × mxxMat1 × Unit} {outputs : mxxMat2 × mxxMat2 × Unit} {L : MxxRuntime.RegularLayout modulus_0}
    (hL : backend.regularLayout modulus_0 8 = some L) (hm : 1 * L.digitCount = 25)
    (h : scope_478 backend model params x_3 x_4 i_2 inputs outputs) :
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
/-- The column-action lane `scope_479`. -/
theorem scope_479.lane {backend : MxxRuntime.BackendContext} {model : MxxRuntime.HashModel} {params : Params} {x_3 : Nat} {x_4 : Nat} {i_2 : Nat} {inputs : mxxMat1 × mxxMat1 × mxxMat1 × mxxMat1 × mxxMat1 × mxxMat1 × mxxMat1 × mxxMat1 × Unit} {outputs : mxxMat2 × mxxMat2 × Unit} {L : MxxRuntime.RegularLayout modulus_0}
    (hL : backend.regularLayout modulus_0 8 = some L) (hm : 1 * L.digitCount = 25)
    (h : scope_479 backend model params x_3 x_4 i_2 inputs outputs) :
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
/-- The column-action lane `scope_480`. -/
theorem scope_480.lane {backend : MxxRuntime.BackendContext} {model : MxxRuntime.HashModel} {params : Params} {x_3 : Nat} {x_4 : Nat} {i_2 : Nat} {inputs : mxxMat1 × mxxMat1 × mxxMat1 × mxxMat1 × mxxMat1 × mxxMat1 × mxxMat1 × mxxMat1 × Unit} {outputs : mxxMat2 × mxxMat2 × Unit} {L : MxxRuntime.RegularLayout modulus_0}
    (hL : backend.regularLayout modulus_0 8 = some L) (hm : 1 * L.digitCount = 25)
    (h : scope_480 backend model params x_3 x_4 i_2 inputs outputs) :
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
/-- The column-action lane `scope_481`. -/
theorem scope_481.lane {backend : MxxRuntime.BackendContext} {model : MxxRuntime.HashModel} {params : Params} {x_3 : Nat} {x_4 : Nat} {i_2 : Nat} {inputs : mxxMat1 × mxxMat1 × mxxMat1 × mxxMat1 × mxxMat1 × mxxMat1 × mxxMat1 × mxxMat1 × Unit} {outputs : mxxMat2 × mxxMat2 × Unit} {L : MxxRuntime.RegularLayout modulus_0}
    (hL : backend.regularLayout modulus_0 8 = some L) (hm : 1 * L.digitCount = 25)
    (h : scope_481 backend model params x_3 x_4 i_2 inputs outputs) :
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
/-- The column-action lane `scope_482`. -/
theorem scope_482.lane {backend : MxxRuntime.BackendContext} {model : MxxRuntime.HashModel} {params : Params} {x_3 : Nat} {x_4 : Nat} {i_2 : Nat} {inputs : mxxMat1 × mxxMat1 × mxxMat1 × mxxMat1 × mxxMat1 × mxxMat1 × mxxMat1 × mxxMat1 × Unit} {outputs : mxxMat2 × mxxMat2 × Unit} {L : MxxRuntime.RegularLayout modulus_0}
    (hL : backend.regularLayout modulus_0 8 = some L) (hm : 1 * L.digitCount = 25)
    (h : scope_482 backend model params x_3 x_4 i_2 inputs outputs) :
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
