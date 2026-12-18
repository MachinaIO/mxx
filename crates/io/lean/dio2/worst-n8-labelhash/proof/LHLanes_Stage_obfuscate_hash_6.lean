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
/-- The member-sum step `scope_1180`. -/
theorem scope_1180.step {backend : MxxRuntime.BackendContext} {model : MxxRuntime.HashModel} {params : Params} {x_3 : Nat} {x_4 : Nat} {i_2 : Nat} {inputs : mxxMat2 × mxxMat2 × (Fin 50 → mxxMat2) × (Fin 50 → mxxMat2) × Unit} {outputs : mxxMat2 × mxxMat2 × Unit} (hi : i_2 + 2 < 50)
    (h : scope_1180 backend model params x_3 x_4 i_2 inputs outputs) :
    outputs = (inputs.1, inputs.2.1, ()) +
      (inputs.2.2.1 ⟨i_2 + 2, hi⟩, inputs.2.2.2.1 ⟨i_2 + 2, hi⟩, ()) := by
  obtain ⟨w_5_0, w_9_0, hc0⟩ := h
  exact LHProof.member_step2 hi hc0.2.2.1 hc0.2.2.2.2.2.1 hc0.2.2.2.2.2.2
/-- The member-sum step `scope_1181`. -/
theorem scope_1181.step {backend : MxxRuntime.BackendContext} {model : MxxRuntime.HashModel} {params : Params} {x_3 : Nat} {x_4 : Nat} {i_2 : Nat} {inputs : mxxMat2 × mxxMat2 × (Fin 50 → mxxMat2) × (Fin 50 → mxxMat2) × Unit} {outputs : mxxMat2 × mxxMat2 × Unit} (hi : i_2 + 2 < 50)
    (h : scope_1181 backend model params x_3 x_4 i_2 inputs outputs) :
    outputs = (inputs.1, inputs.2.1, ()) +
      (inputs.2.2.1 ⟨i_2 + 2, hi⟩, inputs.2.2.2.1 ⟨i_2 + 2, hi⟩, ()) := by
  obtain ⟨w_5_0, w_9_0, hc0⟩ := h
  exact LHProof.member_step2 hi hc0.2.2.1 hc0.2.2.2.2.2.1 hc0.2.2.2.2.2.2
/-- The member-sum step `scope_1182`. -/
theorem scope_1182.step {backend : MxxRuntime.BackendContext} {model : MxxRuntime.HashModel} {params : Params} {x_3 : Nat} {x_4 : Nat} {i_2 : Nat} {inputs : mxxMat2 × mxxMat2 × (Fin 50 → mxxMat2) × (Fin 50 → mxxMat2) × Unit} {outputs : mxxMat2 × mxxMat2 × Unit} (hi : i_2 + 2 < 50)
    (h : scope_1182 backend model params x_3 x_4 i_2 inputs outputs) :
    outputs = (inputs.1, inputs.2.1, ()) +
      (inputs.2.2.1 ⟨i_2 + 2, hi⟩, inputs.2.2.2.1 ⟨i_2 + 2, hi⟩, ()) := by
  obtain ⟨w_5_0, w_9_0, hc0⟩ := h
  exact LHProof.member_step2 hi hc0.2.2.1 hc0.2.2.2.2.2.1 hc0.2.2.2.2.2.2
/-- The member-sum step `scope_1183`. -/
theorem scope_1183.step {backend : MxxRuntime.BackendContext} {model : MxxRuntime.HashModel} {params : Params} {x_3 : Nat} {x_4 : Nat} {i_2 : Nat} {inputs : mxxMat2 × mxxMat2 × (Fin 50 → mxxMat2) × (Fin 50 → mxxMat2) × Unit} {outputs : mxxMat2 × mxxMat2 × Unit} (hi : i_2 + 2 < 50)
    (h : scope_1183 backend model params x_3 x_4 i_2 inputs outputs) :
    outputs = (inputs.1, inputs.2.1, ()) +
      (inputs.2.2.1 ⟨i_2 + 2, hi⟩, inputs.2.2.2.1 ⟨i_2 + 2, hi⟩, ()) := by
  obtain ⟨w_5_0, w_9_0, hc0⟩ := h
  exact LHProof.member_step2 hi hc0.2.2.1 hc0.2.2.2.2.2.1 hc0.2.2.2.2.2.2
/-- The member-sum step `scope_1184`. -/
theorem scope_1184.step {backend : MxxRuntime.BackendContext} {model : MxxRuntime.HashModel} {params : Params} {x_3 : Nat} {x_4 : Nat} {i_2 : Nat} {inputs : mxxMat2 × mxxMat2 × (Fin 50 → mxxMat2) × (Fin 50 → mxxMat2) × Unit} {outputs : mxxMat2 × mxxMat2 × Unit} (hi : i_2 + 2 < 50)
    (h : scope_1184 backend model params x_3 x_4 i_2 inputs outputs) :
    outputs = (inputs.1, inputs.2.1, ()) +
      (inputs.2.2.1 ⟨i_2 + 2, hi⟩, inputs.2.2.2.1 ⟨i_2 + 2, hi⟩, ()) := by
  obtain ⟨w_5_0, w_9_0, hc0⟩ := h
  exact LHProof.member_step2 hi hc0.2.2.1 hc0.2.2.2.2.2.1 hc0.2.2.2.2.2.2
/-- The member-sum step `scope_1185`. -/
theorem scope_1185.step {backend : MxxRuntime.BackendContext} {model : MxxRuntime.HashModel} {params : Params} {x_3 : Nat} {x_4 : Nat} {i_2 : Nat} {inputs : mxxMat2 × mxxMat2 × (Fin 50 → mxxMat2) × (Fin 50 → mxxMat2) × Unit} {outputs : mxxMat2 × mxxMat2 × Unit} (hi : i_2 + 2 < 50)
    (h : scope_1185 backend model params x_3 x_4 i_2 inputs outputs) :
    outputs = (inputs.1, inputs.2.1, ()) +
      (inputs.2.2.1 ⟨i_2 + 2, hi⟩, inputs.2.2.2.1 ⟨i_2 + 2, hi⟩, ()) := by
  obtain ⟨w_5_0, w_9_0, hc0⟩ := h
  exact LHProof.member_step2 hi hc0.2.2.1 hc0.2.2.2.2.2.1 hc0.2.2.2.2.2.2
/-- The column-action lane `scope_360`. -/
theorem scope_360.lane {backend : MxxRuntime.BackendContext} {model : MxxRuntime.HashModel} {params : Params} {x_3 : Nat} {x_4 : Nat} {i_2 : Nat} {inputs : mxxMat1 × mxxMat1 × mxxMat1 × mxxMat1 × mxxMat1 × mxxMat1 × mxxMat1 × mxxMat1 × Unit} {outputs : mxxMat2 × mxxMat2 × Unit} {L : MxxRuntime.RegularLayout modulus_0}
    (hL : backend.regularLayout modulus_0 8 = some L) (hm : 1 * L.digitCount = 25)
    (h : scope_360 backend model params x_3 x_4 i_2 inputs outputs) :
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
/-- The column-action lane `scope_361`. -/
theorem scope_361.lane {backend : MxxRuntime.BackendContext} {model : MxxRuntime.HashModel} {params : Params} {x_3 : Nat} {x_4 : Nat} {i_2 : Nat} {inputs : mxxMat1 × mxxMat1 × mxxMat1 × mxxMat1 × mxxMat1 × mxxMat1 × mxxMat1 × mxxMat1 × Unit} {outputs : mxxMat2 × mxxMat2 × Unit} {L : MxxRuntime.RegularLayout modulus_0}
    (hL : backend.regularLayout modulus_0 8 = some L) (hm : 1 * L.digitCount = 25)
    (h : scope_361 backend model params x_3 x_4 i_2 inputs outputs) :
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
/-- The column-action lane `scope_362`. -/
theorem scope_362.lane {backend : MxxRuntime.BackendContext} {model : MxxRuntime.HashModel} {params : Params} {x_3 : Nat} {x_4 : Nat} {i_2 : Nat} {inputs : mxxMat1 × mxxMat1 × mxxMat1 × mxxMat1 × mxxMat1 × mxxMat1 × mxxMat1 × mxxMat1 × Unit} {outputs : mxxMat2 × mxxMat2 × Unit} {L : MxxRuntime.RegularLayout modulus_0}
    (hL : backend.regularLayout modulus_0 8 = some L) (hm : 1 * L.digitCount = 25)
    (h : scope_362 backend model params x_3 x_4 i_2 inputs outputs) :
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
/-- The column-action lane `scope_372`. -/
theorem scope_372.lane {backend : MxxRuntime.BackendContext} {model : MxxRuntime.HashModel} {params : Params} {x_3 : Nat} {x_4 : Nat} {i_2 : Nat} {inputs : mxxMat1 × mxxMat1 × mxxMat1 × mxxMat1 × mxxMat1 × mxxMat1 × mxxMat1 × mxxMat1 × Unit} {outputs : mxxMat2 × mxxMat2 × Unit} {L : MxxRuntime.RegularLayout modulus_0}
    (hL : backend.regularLayout modulus_0 8 = some L) (hm : 1 * L.digitCount = 25)
    (h : scope_372 backend model params x_3 x_4 i_2 inputs outputs) :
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
/-- The column-action lane `scope_373`. -/
theorem scope_373.lane {backend : MxxRuntime.BackendContext} {model : MxxRuntime.HashModel} {params : Params} {x_3 : Nat} {x_4 : Nat} {i_2 : Nat} {inputs : mxxMat1 × mxxMat1 × mxxMat1 × mxxMat1 × mxxMat1 × mxxMat1 × mxxMat1 × mxxMat1 × Unit} {outputs : mxxMat2 × mxxMat2 × Unit} {L : MxxRuntime.RegularLayout modulus_0}
    (hL : backend.regularLayout modulus_0 8 = some L) (hm : 1 * L.digitCount = 25)
    (h : scope_373 backend model params x_3 x_4 i_2 inputs outputs) :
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
/-- The column-action lane `scope_374`. -/
theorem scope_374.lane {backend : MxxRuntime.BackendContext} {model : MxxRuntime.HashModel} {params : Params} {x_3 : Nat} {x_4 : Nat} {i_2 : Nat} {inputs : mxxMat1 × mxxMat1 × mxxMat1 × mxxMat1 × mxxMat1 × mxxMat1 × mxxMat1 × mxxMat1 × Unit} {outputs : mxxMat2 × mxxMat2 × Unit} {L : MxxRuntime.RegularLayout modulus_0}
    (hL : backend.regularLayout modulus_0 8 = some L) (hm : 1 * L.digitCount = 25)
    (h : scope_374 backend model params x_3 x_4 i_2 inputs outputs) :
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
/-- The column-action lane `scope_375`. -/
theorem scope_375.lane {backend : MxxRuntime.BackendContext} {model : MxxRuntime.HashModel} {params : Params} {x_3 : Nat} {x_4 : Nat} {i_2 : Nat} {inputs : mxxMat1 × mxxMat1 × mxxMat1 × mxxMat1 × mxxMat1 × mxxMat1 × mxxMat1 × mxxMat1 × Unit} {outputs : mxxMat2 × mxxMat2 × Unit} {L : MxxRuntime.RegularLayout modulus_0}
    (hL : backend.regularLayout modulus_0 8 = some L) (hm : 1 * L.digitCount = 25)
    (h : scope_375 backend model params x_3 x_4 i_2 inputs outputs) :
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
/-- The column-action lane `scope_376`. -/
theorem scope_376.lane {backend : MxxRuntime.BackendContext} {model : MxxRuntime.HashModel} {params : Params} {x_3 : Nat} {x_4 : Nat} {i_2 : Nat} {inputs : mxxMat1 × mxxMat1 × mxxMat1 × mxxMat1 × mxxMat1 × mxxMat1 × mxxMat1 × mxxMat1 × Unit} {outputs : mxxMat2 × mxxMat2 × Unit} {L : MxxRuntime.RegularLayout modulus_0}
    (hL : backend.regularLayout modulus_0 8 = some L) (hm : 1 * L.digitCount = 25)
    (h : scope_376 backend model params x_3 x_4 i_2 inputs outputs) :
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
/-- The column-action lane `scope_377`. -/
theorem scope_377.lane {backend : MxxRuntime.BackendContext} {model : MxxRuntime.HashModel} {params : Params} {x_3 : Nat} {x_4 : Nat} {i_2 : Nat} {inputs : mxxMat1 × mxxMat1 × mxxMat1 × mxxMat1 × mxxMat1 × mxxMat1 × mxxMat1 × mxxMat1 × Unit} {outputs : mxxMat2 × mxxMat2 × Unit} {L : MxxRuntime.RegularLayout modulus_0}
    (hL : backend.regularLayout modulus_0 8 = some L) (hm : 1 * L.digitCount = 25)
    (h : scope_377 backend model params x_3 x_4 i_2 inputs outputs) :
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
/-- The column-action lane `scope_378`. -/
theorem scope_378.lane {backend : MxxRuntime.BackendContext} {model : MxxRuntime.HashModel} {params : Params} {x_3 : Nat} {x_4 : Nat} {i_2 : Nat} {inputs : mxxMat1 × mxxMat1 × mxxMat1 × mxxMat1 × mxxMat1 × mxxMat1 × mxxMat1 × mxxMat1 × Unit} {outputs : mxxMat2 × mxxMat2 × Unit} {L : MxxRuntime.RegularLayout modulus_0}
    (hL : backend.regularLayout modulus_0 8 = some L) (hm : 1 * L.digitCount = 25)
    (h : scope_378 backend model params x_3 x_4 i_2 inputs outputs) :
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
/-- The column-action lane `scope_379`. -/
theorem scope_379.lane {backend : MxxRuntime.BackendContext} {model : MxxRuntime.HashModel} {params : Params} {x_3 : Nat} {x_4 : Nat} {i_2 : Nat} {inputs : mxxMat1 × mxxMat1 × mxxMat1 × mxxMat1 × mxxMat1 × mxxMat1 × mxxMat1 × mxxMat1 × Unit} {outputs : mxxMat2 × mxxMat2 × Unit} {L : MxxRuntime.RegularLayout modulus_0}
    (hL : backend.regularLayout modulus_0 8 = some L) (hm : 1 * L.digitCount = 25)
    (h : scope_379 backend model params x_3 x_4 i_2 inputs outputs) :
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
/-- The column-action lane `scope_380`. -/
theorem scope_380.lane {backend : MxxRuntime.BackendContext} {model : MxxRuntime.HashModel} {params : Params} {x_3 : Nat} {x_4 : Nat} {i_2 : Nat} {inputs : mxxMat1 × mxxMat1 × mxxMat1 × mxxMat1 × mxxMat1 × mxxMat1 × mxxMat1 × mxxMat1 × Unit} {outputs : mxxMat2 × mxxMat2 × Unit} {L : MxxRuntime.RegularLayout modulus_0}
    (hL : backend.regularLayout modulus_0 8 = some L) (hm : 1 * L.digitCount = 25)
    (h : scope_380 backend model params x_3 x_4 i_2 inputs outputs) :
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
/-- The column-action lane `scope_381`. -/
theorem scope_381.lane {backend : MxxRuntime.BackendContext} {model : MxxRuntime.HashModel} {params : Params} {x_3 : Nat} {x_4 : Nat} {i_2 : Nat} {inputs : mxxMat1 × mxxMat1 × mxxMat1 × mxxMat1 × mxxMat1 × mxxMat1 × mxxMat1 × mxxMat1 × Unit} {outputs : mxxMat2 × mxxMat2 × Unit} {L : MxxRuntime.RegularLayout modulus_0}
    (hL : backend.regularLayout modulus_0 8 = some L) (hm : 1 * L.digitCount = 25)
    (h : scope_381 backend model params x_3 x_4 i_2 inputs outputs) :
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
/-- The column-action lane `scope_382`. -/
theorem scope_382.lane {backend : MxxRuntime.BackendContext} {model : MxxRuntime.HashModel} {params : Params} {x_3 : Nat} {x_4 : Nat} {i_2 : Nat} {inputs : mxxMat1 × mxxMat1 × mxxMat1 × mxxMat1 × mxxMat1 × mxxMat1 × mxxMat1 × mxxMat1 × Unit} {outputs : mxxMat2 × mxxMat2 × Unit} {L : MxxRuntime.RegularLayout modulus_0}
    (hL : backend.regularLayout modulus_0 8 = some L) (hm : 1 * L.digitCount = 25)
    (h : scope_382 backend model params x_3 x_4 i_2 inputs outputs) :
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
/-- The column-action lane `scope_383`. -/
theorem scope_383.lane {backend : MxxRuntime.BackendContext} {model : MxxRuntime.HashModel} {params : Params} {x_3 : Nat} {x_4 : Nat} {i_2 : Nat} {inputs : mxxMat1 × mxxMat1 × mxxMat1 × mxxMat1 × mxxMat1 × mxxMat1 × mxxMat1 × mxxMat1 × Unit} {outputs : mxxMat2 × mxxMat2 × Unit} {L : MxxRuntime.RegularLayout modulus_0}
    (hL : backend.regularLayout modulus_0 8 = some L) (hm : 1 * L.digitCount = 25)
    (h : scope_383 backend model params x_3 x_4 i_2 inputs outputs) :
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
/-- The column-action lane `scope_384`. -/
theorem scope_384.lane {backend : MxxRuntime.BackendContext} {model : MxxRuntime.HashModel} {params : Params} {x_3 : Nat} {x_4 : Nat} {i_2 : Nat} {inputs : mxxMat1 × mxxMat1 × mxxMat1 × mxxMat1 × mxxMat1 × mxxMat1 × mxxMat1 × mxxMat1 × Unit} {outputs : mxxMat2 × mxxMat2 × Unit} {L : MxxRuntime.RegularLayout modulus_0}
    (hL : backend.regularLayout modulus_0 8 = some L) (hm : 1 * L.digitCount = 25)
    (h : scope_384 backend model params x_3 x_4 i_2 inputs outputs) :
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
/-- The column-action lane `scope_385`. -/
theorem scope_385.lane {backend : MxxRuntime.BackendContext} {model : MxxRuntime.HashModel} {params : Params} {x_3 : Nat} {x_4 : Nat} {i_2 : Nat} {inputs : mxxMat1 × mxxMat1 × mxxMat1 × mxxMat1 × mxxMat1 × mxxMat1 × mxxMat1 × mxxMat1 × Unit} {outputs : mxxMat2 × mxxMat2 × Unit} {L : MxxRuntime.RegularLayout modulus_0}
    (hL : backend.regularLayout modulus_0 8 = some L) (hm : 1 * L.digitCount = 25)
    (h : scope_385 backend model params x_3 x_4 i_2 inputs outputs) :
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
/-- The column-action lane `scope_386`. -/
theorem scope_386.lane {backend : MxxRuntime.BackendContext} {model : MxxRuntime.HashModel} {params : Params} {x_3 : Nat} {x_4 : Nat} {i_2 : Nat} {inputs : mxxMat1 × mxxMat1 × mxxMat1 × mxxMat1 × mxxMat1 × mxxMat1 × mxxMat1 × mxxMat1 × Unit} {outputs : mxxMat2 × mxxMat2 × Unit} {L : MxxRuntime.RegularLayout modulus_0}
    (hL : backend.regularLayout modulus_0 8 = some L) (hm : 1 * L.digitCount = 25)
    (h : scope_386 backend model params x_3 x_4 i_2 inputs outputs) :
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
/-- The column-action lane `scope_387`. -/
theorem scope_387.lane {backend : MxxRuntime.BackendContext} {model : MxxRuntime.HashModel} {params : Params} {x_3 : Nat} {x_4 : Nat} {i_2 : Nat} {inputs : mxxMat1 × mxxMat1 × mxxMat1 × mxxMat1 × mxxMat1 × mxxMat1 × mxxMat1 × mxxMat1 × Unit} {outputs : mxxMat2 × mxxMat2 × Unit} {L : MxxRuntime.RegularLayout modulus_0}
    (hL : backend.regularLayout modulus_0 8 = some L) (hm : 1 * L.digitCount = 25)
    (h : scope_387 backend model params x_3 x_4 i_2 inputs outputs) :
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
/-- The column-action lane `scope_388`. -/
theorem scope_388.lane {backend : MxxRuntime.BackendContext} {model : MxxRuntime.HashModel} {params : Params} {x_3 : Nat} {x_4 : Nat} {i_2 : Nat} {inputs : mxxMat1 × mxxMat1 × mxxMat1 × mxxMat1 × mxxMat1 × mxxMat1 × mxxMat1 × mxxMat1 × Unit} {outputs : mxxMat2 × mxxMat2 × Unit} {L : MxxRuntime.RegularLayout modulus_0}
    (hL : backend.regularLayout modulus_0 8 = some L) (hm : 1 * L.digitCount = 25)
    (h : scope_388 backend model params x_3 x_4 i_2 inputs outputs) :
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
/-- The column-action lane `scope_389`. -/
theorem scope_389.lane {backend : MxxRuntime.BackendContext} {model : MxxRuntime.HashModel} {params : Params} {x_3 : Nat} {x_4 : Nat} {i_2 : Nat} {inputs : mxxMat1 × mxxMat1 × mxxMat1 × mxxMat1 × mxxMat1 × mxxMat1 × mxxMat1 × mxxMat1 × Unit} {outputs : mxxMat2 × mxxMat2 × Unit} {L : MxxRuntime.RegularLayout modulus_0}
    (hL : backend.regularLayout modulus_0 8 = some L) (hm : 1 * L.digitCount = 25)
    (h : scope_389 backend model params x_3 x_4 i_2 inputs outputs) :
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
/-- The column-action lane `scope_390`. -/
theorem scope_390.lane {backend : MxxRuntime.BackendContext} {model : MxxRuntime.HashModel} {params : Params} {x_3 : Nat} {x_4 : Nat} {i_2 : Nat} {inputs : mxxMat1 × mxxMat1 × mxxMat1 × mxxMat1 × mxxMat1 × mxxMat1 × mxxMat1 × mxxMat1 × Unit} {outputs : mxxMat2 × mxxMat2 × Unit} {L : MxxRuntime.RegularLayout modulus_0}
    (hL : backend.regularLayout modulus_0 8 = some L) (hm : 1 * L.digitCount = 25)
    (h : scope_390 backend model params x_3 x_4 i_2 inputs outputs) :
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
/-- The column-action lane `scope_391`. -/
theorem scope_391.lane {backend : MxxRuntime.BackendContext} {model : MxxRuntime.HashModel} {params : Params} {x_3 : Nat} {x_4 : Nat} {i_2 : Nat} {inputs : mxxMat1 × mxxMat1 × mxxMat1 × mxxMat1 × mxxMat1 × mxxMat1 × mxxMat1 × mxxMat1 × Unit} {outputs : mxxMat2 × mxxMat2 × Unit} {L : MxxRuntime.RegularLayout modulus_0}
    (hL : backend.regularLayout modulus_0 8 = some L) (hm : 1 * L.digitCount = 25)
    (h : scope_391 backend model params x_3 x_4 i_2 inputs outputs) :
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
/-- The column-action lane `scope_392`. -/
theorem scope_392.lane {backend : MxxRuntime.BackendContext} {model : MxxRuntime.HashModel} {params : Params} {x_3 : Nat} {x_4 : Nat} {i_2 : Nat} {inputs : mxxMat1 × mxxMat1 × mxxMat1 × mxxMat1 × mxxMat1 × mxxMat1 × mxxMat1 × mxxMat1 × Unit} {outputs : mxxMat2 × mxxMat2 × Unit} {L : MxxRuntime.RegularLayout modulus_0}
    (hL : backend.regularLayout modulus_0 8 = some L) (hm : 1 * L.digitCount = 25)
    (h : scope_392 backend model params x_3 x_4 i_2 inputs outputs) :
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
