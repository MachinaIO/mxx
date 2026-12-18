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
/-- The member-sum step `scope_1060`. -/
theorem scope_1060.step {backend : MxxRuntime.BackendContext} {model : MxxRuntime.HashModel} {params : Params} {x_3 : Nat} {x_4 : Nat} {i_2 : Nat} {inputs : mxxMat2 × mxxMat2 × (Fin 50 → mxxMat2) × (Fin 50 → mxxMat2) × Unit} {outputs : mxxMat2 × mxxMat2 × Unit} (hi : i_2 + 2 < 50)
    (h : scope_1060 backend model params x_3 x_4 i_2 inputs outputs) :
    outputs = (inputs.1, inputs.2.1, ()) +
      (inputs.2.2.1 ⟨i_2 + 2, hi⟩, inputs.2.2.2.1 ⟨i_2 + 2, hi⟩, ()) := by
  obtain ⟨w_5_0, w_9_0, hc0⟩ := h
  exact LHProof.member_step2 hi hc0.2.2.1 hc0.2.2.2.2.2.1 hc0.2.2.2.2.2.2
/-- The member-sum step `scope_1061`. -/
theorem scope_1061.step {backend : MxxRuntime.BackendContext} {model : MxxRuntime.HashModel} {params : Params} {x_3 : Nat} {x_4 : Nat} {i_2 : Nat} {inputs : mxxMat2 × mxxMat2 × (Fin 50 → mxxMat2) × (Fin 50 → mxxMat2) × Unit} {outputs : mxxMat2 × mxxMat2 × Unit} (hi : i_2 + 2 < 50)
    (h : scope_1061 backend model params x_3 x_4 i_2 inputs outputs) :
    outputs = (inputs.1, inputs.2.1, ()) +
      (inputs.2.2.1 ⟨i_2 + 2, hi⟩, inputs.2.2.2.1 ⟨i_2 + 2, hi⟩, ()) := by
  obtain ⟨w_5_0, w_9_0, hc0⟩ := h
  exact LHProof.member_step2 hi hc0.2.2.1 hc0.2.2.2.2.2.1 hc0.2.2.2.2.2.2
/-- The member-sum step `scope_1062`. -/
theorem scope_1062.step {backend : MxxRuntime.BackendContext} {model : MxxRuntime.HashModel} {params : Params} {x_3 : Nat} {x_4 : Nat} {i_2 : Nat} {inputs : mxxMat2 × mxxMat2 × (Fin 50 → mxxMat2) × (Fin 50 → mxxMat2) × Unit} {outputs : mxxMat2 × mxxMat2 × Unit} (hi : i_2 + 2 < 50)
    (h : scope_1062 backend model params x_3 x_4 i_2 inputs outputs) :
    outputs = (inputs.1, inputs.2.1, ()) +
      (inputs.2.2.1 ⟨i_2 + 2, hi⟩, inputs.2.2.2.1 ⟨i_2 + 2, hi⟩, ()) := by
  obtain ⟨w_5_0, w_9_0, hc0⟩ := h
  exact LHProof.member_step2 hi hc0.2.2.1 hc0.2.2.2.2.2.1 hc0.2.2.2.2.2.2
/-- The member-sum step `scope_1063`. -/
theorem scope_1063.step {backend : MxxRuntime.BackendContext} {model : MxxRuntime.HashModel} {params : Params} {x_3 : Nat} {x_4 : Nat} {i_2 : Nat} {inputs : mxxMat2 × mxxMat2 × (Fin 50 → mxxMat2) × (Fin 50 → mxxMat2) × Unit} {outputs : mxxMat2 × mxxMat2 × Unit} (hi : i_2 + 2 < 50)
    (h : scope_1063 backend model params x_3 x_4 i_2 inputs outputs) :
    outputs = (inputs.1, inputs.2.1, ()) +
      (inputs.2.2.1 ⟨i_2 + 2, hi⟩, inputs.2.2.2.1 ⟨i_2 + 2, hi⟩, ()) := by
  obtain ⟨w_5_0, w_9_0, hc0⟩ := h
  exact LHProof.member_step2 hi hc0.2.2.1 hc0.2.2.2.2.2.1 hc0.2.2.2.2.2.2
/-- The member-sum step `scope_1064`. -/
theorem scope_1064.step {backend : MxxRuntime.BackendContext} {model : MxxRuntime.HashModel} {params : Params} {x_3 : Nat} {x_4 : Nat} {i_2 : Nat} {inputs : mxxMat2 × mxxMat2 × (Fin 50 → mxxMat2) × (Fin 50 → mxxMat2) × Unit} {outputs : mxxMat2 × mxxMat2 × Unit} (hi : i_2 + 2 < 50)
    (h : scope_1064 backend model params x_3 x_4 i_2 inputs outputs) :
    outputs = (inputs.1, inputs.2.1, ()) +
      (inputs.2.2.1 ⟨i_2 + 2, hi⟩, inputs.2.2.2.1 ⟨i_2 + 2, hi⟩, ()) := by
  obtain ⟨w_5_0, w_9_0, hc0⟩ := h
  exact LHProof.member_step2 hi hc0.2.2.1 hc0.2.2.2.2.2.1 hc0.2.2.2.2.2.2
/-- The member-sum step `scope_1065`. -/
theorem scope_1065.step {backend : MxxRuntime.BackendContext} {model : MxxRuntime.HashModel} {params : Params} {x_3 : Nat} {x_4 : Nat} {i_2 : Nat} {inputs : mxxMat2 × mxxMat2 × (Fin 50 → mxxMat2) × (Fin 50 → mxxMat2) × Unit} {outputs : mxxMat2 × mxxMat2 × Unit} (hi : i_2 + 2 < 50)
    (h : scope_1065 backend model params x_3 x_4 i_2 inputs outputs) :
    outputs = (inputs.1, inputs.2.1, ()) +
      (inputs.2.2.1 ⟨i_2 + 2, hi⟩, inputs.2.2.2.1 ⟨i_2 + 2, hi⟩, ()) := by
  obtain ⟨w_5_0, w_9_0, hc0⟩ := h
  exact LHProof.member_step2 hi hc0.2.2.1 hc0.2.2.2.2.2.1 hc0.2.2.2.2.2.2
/-- The member-sum step `scope_1066`. -/
theorem scope_1066.step {backend : MxxRuntime.BackendContext} {model : MxxRuntime.HashModel} {params : Params} {x_3 : Nat} {x_4 : Nat} {i_2 : Nat} {inputs : mxxMat2 × mxxMat2 × (Fin 50 → mxxMat2) × (Fin 50 → mxxMat2) × Unit} {outputs : mxxMat2 × mxxMat2 × Unit} (hi : i_2 + 2 < 50)
    (h : scope_1066 backend model params x_3 x_4 i_2 inputs outputs) :
    outputs = (inputs.1, inputs.2.1, ()) +
      (inputs.2.2.1 ⟨i_2 + 2, hi⟩, inputs.2.2.2.1 ⟨i_2 + 2, hi⟩, ()) := by
  obtain ⟨w_5_0, w_9_0, hc0⟩ := h
  exact LHProof.member_step2 hi hc0.2.2.1 hc0.2.2.2.2.2.1 hc0.2.2.2.2.2.2
/-- The member-sum step `scope_1067`. -/
theorem scope_1067.step {backend : MxxRuntime.BackendContext} {model : MxxRuntime.HashModel} {params : Params} {x_3 : Nat} {x_4 : Nat} {i_2 : Nat} {inputs : mxxMat2 × mxxMat2 × (Fin 50 → mxxMat2) × (Fin 50 → mxxMat2) × Unit} {outputs : mxxMat2 × mxxMat2 × Unit} (hi : i_2 + 2 < 50)
    (h : scope_1067 backend model params x_3 x_4 i_2 inputs outputs) :
    outputs = (inputs.1, inputs.2.1, ()) +
      (inputs.2.2.1 ⟨i_2 + 2, hi⟩, inputs.2.2.2.1 ⟨i_2 + 2, hi⟩, ()) := by
  obtain ⟨w_5_0, w_9_0, hc0⟩ := h
  exact LHProof.member_step2 hi hc0.2.2.1 hc0.2.2.2.2.2.1 hc0.2.2.2.2.2.2
/-- The member-sum step `scope_1068`. -/
theorem scope_1068.step {backend : MxxRuntime.BackendContext} {model : MxxRuntime.HashModel} {params : Params} {x_3 : Nat} {x_4 : Nat} {i_2 : Nat} {inputs : mxxMat2 × mxxMat2 × (Fin 50 → mxxMat2) × (Fin 50 → mxxMat2) × Unit} {outputs : mxxMat2 × mxxMat2 × Unit} (hi : i_2 + 2 < 50)
    (h : scope_1068 backend model params x_3 x_4 i_2 inputs outputs) :
    outputs = (inputs.1, inputs.2.1, ()) +
      (inputs.2.2.1 ⟨i_2 + 2, hi⟩, inputs.2.2.2.1 ⟨i_2 + 2, hi⟩, ()) := by
  obtain ⟨w_5_0, w_9_0, hc0⟩ := h
  exact LHProof.member_step2 hi hc0.2.2.1 hc0.2.2.2.2.2.1 hc0.2.2.2.2.2.2
/-- The member-sum step `scope_1069`. -/
theorem scope_1069.step {backend : MxxRuntime.BackendContext} {model : MxxRuntime.HashModel} {params : Params} {x_3 : Nat} {x_4 : Nat} {i_2 : Nat} {inputs : mxxMat2 × mxxMat2 × (Fin 50 → mxxMat2) × (Fin 50 → mxxMat2) × Unit} {outputs : mxxMat2 × mxxMat2 × Unit} (hi : i_2 + 2 < 50)
    (h : scope_1069 backend model params x_3 x_4 i_2 inputs outputs) :
    outputs = (inputs.1, inputs.2.1, ()) +
      (inputs.2.2.1 ⟨i_2 + 2, hi⟩, inputs.2.2.2.1 ⟨i_2 + 2, hi⟩, ()) := by
  obtain ⟨w_5_0, w_9_0, hc0⟩ := h
  exact LHProof.member_step2 hi hc0.2.2.1 hc0.2.2.2.2.2.1 hc0.2.2.2.2.2.2
/-- The member-sum step `scope_1070`. -/
theorem scope_1070.step {backend : MxxRuntime.BackendContext} {model : MxxRuntime.HashModel} {params : Params} {x_3 : Nat} {x_4 : Nat} {i_2 : Nat} {inputs : mxxMat2 × mxxMat2 × (Fin 50 → mxxMat2) × (Fin 50 → mxxMat2) × Unit} {outputs : mxxMat2 × mxxMat2 × Unit} (hi : i_2 + 2 < 50)
    (h : scope_1070 backend model params x_3 x_4 i_2 inputs outputs) :
    outputs = (inputs.1, inputs.2.1, ()) +
      (inputs.2.2.1 ⟨i_2 + 2, hi⟩, inputs.2.2.2.1 ⟨i_2 + 2, hi⟩, ()) := by
  obtain ⟨w_5_0, w_9_0, hc0⟩ := h
  exact LHProof.member_step2 hi hc0.2.2.1 hc0.2.2.2.2.2.1 hc0.2.2.2.2.2.2
/-- The member-sum step `scope_1071`. -/
theorem scope_1071.step {backend : MxxRuntime.BackendContext} {model : MxxRuntime.HashModel} {params : Params} {x_3 : Nat} {x_4 : Nat} {i_2 : Nat} {inputs : mxxMat2 × mxxMat2 × (Fin 50 → mxxMat2) × (Fin 50 → mxxMat2) × Unit} {outputs : mxxMat2 × mxxMat2 × Unit} (hi : i_2 + 2 < 50)
    (h : scope_1071 backend model params x_3 x_4 i_2 inputs outputs) :
    outputs = (inputs.1, inputs.2.1, ()) +
      (inputs.2.2.1 ⟨i_2 + 2, hi⟩, inputs.2.2.2.1 ⟨i_2 + 2, hi⟩, ()) := by
  obtain ⟨w_5_0, w_9_0, hc0⟩ := h
  exact LHProof.member_step2 hi hc0.2.2.1 hc0.2.2.2.2.2.1 hc0.2.2.2.2.2.2
/-- The member-sum step `scope_1072`. -/
theorem scope_1072.step {backend : MxxRuntime.BackendContext} {model : MxxRuntime.HashModel} {params : Params} {x_3 : Nat} {x_4 : Nat} {i_2 : Nat} {inputs : mxxMat2 × mxxMat2 × (Fin 50 → mxxMat2) × (Fin 50 → mxxMat2) × Unit} {outputs : mxxMat2 × mxxMat2 × Unit} (hi : i_2 + 2 < 50)
    (h : scope_1072 backend model params x_3 x_4 i_2 inputs outputs) :
    outputs = (inputs.1, inputs.2.1, ()) +
      (inputs.2.2.1 ⟨i_2 + 2, hi⟩, inputs.2.2.2.1 ⟨i_2 + 2, hi⟩, ()) := by
  obtain ⟨w_5_0, w_9_0, hc0⟩ := h
  exact LHProof.member_step2 hi hc0.2.2.1 hc0.2.2.2.2.2.1 hc0.2.2.2.2.2.2
/-- The member-sum step `scope_1073`. -/
theorem scope_1073.step {backend : MxxRuntime.BackendContext} {model : MxxRuntime.HashModel} {params : Params} {x_3 : Nat} {x_4 : Nat} {i_2 : Nat} {inputs : mxxMat2 × mxxMat2 × (Fin 50 → mxxMat2) × (Fin 50 → mxxMat2) × Unit} {outputs : mxxMat2 × mxxMat2 × Unit} (hi : i_2 + 2 < 50)
    (h : scope_1073 backend model params x_3 x_4 i_2 inputs outputs) :
    outputs = (inputs.1, inputs.2.1, ()) +
      (inputs.2.2.1 ⟨i_2 + 2, hi⟩, inputs.2.2.2.1 ⟨i_2 + 2, hi⟩, ()) := by
  obtain ⟨w_5_0, w_9_0, hc0⟩ := h
  exact LHProof.member_step2 hi hc0.2.2.1 hc0.2.2.2.2.2.1 hc0.2.2.2.2.2.2
/-- The member-sum step `scope_1074`. -/
theorem scope_1074.step {backend : MxxRuntime.BackendContext} {model : MxxRuntime.HashModel} {params : Params} {x_3 : Nat} {x_4 : Nat} {i_2 : Nat} {inputs : mxxMat2 × mxxMat2 × (Fin 50 → mxxMat2) × (Fin 50 → mxxMat2) × Unit} {outputs : mxxMat2 × mxxMat2 × Unit} (hi : i_2 + 2 < 50)
    (h : scope_1074 backend model params x_3 x_4 i_2 inputs outputs) :
    outputs = (inputs.1, inputs.2.1, ()) +
      (inputs.2.2.1 ⟨i_2 + 2, hi⟩, inputs.2.2.2.1 ⟨i_2 + 2, hi⟩, ()) := by
  obtain ⟨w_5_0, w_9_0, hc0⟩ := h
  exact LHProof.member_step2 hi hc0.2.2.1 hc0.2.2.2.2.2.1 hc0.2.2.2.2.2.2
/-- The member-sum step `scope_1075`. -/
theorem scope_1075.step {backend : MxxRuntime.BackendContext} {model : MxxRuntime.HashModel} {params : Params} {x_3 : Nat} {x_4 : Nat} {i_2 : Nat} {inputs : mxxMat2 × mxxMat2 × (Fin 50 → mxxMat2) × (Fin 50 → mxxMat2) × Unit} {outputs : mxxMat2 × mxxMat2 × Unit} (hi : i_2 + 2 < 50)
    (h : scope_1075 backend model params x_3 x_4 i_2 inputs outputs) :
    outputs = (inputs.1, inputs.2.1, ()) +
      (inputs.2.2.1 ⟨i_2 + 2, hi⟩, inputs.2.2.2.1 ⟨i_2 + 2, hi⟩, ()) := by
  obtain ⟨w_5_0, w_9_0, hc0⟩ := h
  exact LHProof.member_step2 hi hc0.2.2.1 hc0.2.2.2.2.2.1 hc0.2.2.2.2.2.2
/-- The member-sum step `scope_1076`. -/
theorem scope_1076.step {backend : MxxRuntime.BackendContext} {model : MxxRuntime.HashModel} {params : Params} {x_3 : Nat} {x_4 : Nat} {i_2 : Nat} {inputs : mxxMat2 × mxxMat2 × (Fin 50 → mxxMat2) × (Fin 50 → mxxMat2) × Unit} {outputs : mxxMat2 × mxxMat2 × Unit} (hi : i_2 + 2 < 50)
    (h : scope_1076 backend model params x_3 x_4 i_2 inputs outputs) :
    outputs = (inputs.1, inputs.2.1, ()) +
      (inputs.2.2.1 ⟨i_2 + 2, hi⟩, inputs.2.2.2.1 ⟨i_2 + 2, hi⟩, ()) := by
  obtain ⟨w_5_0, w_9_0, hc0⟩ := h
  exact LHProof.member_step2 hi hc0.2.2.1 hc0.2.2.2.2.2.1 hc0.2.2.2.2.2.2
/-- The member-sum step `scope_1077`. -/
theorem scope_1077.step {backend : MxxRuntime.BackendContext} {model : MxxRuntime.HashModel} {params : Params} {x_3 : Nat} {x_4 : Nat} {i_2 : Nat} {inputs : mxxMat2 × mxxMat2 × (Fin 50 → mxxMat2) × (Fin 50 → mxxMat2) × Unit} {outputs : mxxMat2 × mxxMat2 × Unit} (hi : i_2 + 2 < 50)
    (h : scope_1077 backend model params x_3 x_4 i_2 inputs outputs) :
    outputs = (inputs.1, inputs.2.1, ()) +
      (inputs.2.2.1 ⟨i_2 + 2, hi⟩, inputs.2.2.2.1 ⟨i_2 + 2, hi⟩, ()) := by
  obtain ⟨w_5_0, w_9_0, hc0⟩ := h
  exact LHProof.member_step2 hi hc0.2.2.1 hc0.2.2.2.2.2.1 hc0.2.2.2.2.2.2
/-- The member-sum step `scope_1078`. -/
theorem scope_1078.step {backend : MxxRuntime.BackendContext} {model : MxxRuntime.HashModel} {params : Params} {x_3 : Nat} {x_4 : Nat} {i_2 : Nat} {inputs : mxxMat2 × mxxMat2 × (Fin 50 → mxxMat2) × (Fin 50 → mxxMat2) × Unit} {outputs : mxxMat2 × mxxMat2 × Unit} (hi : i_2 + 2 < 50)
    (h : scope_1078 backend model params x_3 x_4 i_2 inputs outputs) :
    outputs = (inputs.1, inputs.2.1, ()) +
      (inputs.2.2.1 ⟨i_2 + 2, hi⟩, inputs.2.2.2.1 ⟨i_2 + 2, hi⟩, ()) := by
  obtain ⟨w_5_0, w_9_0, hc0⟩ := h
  exact LHProof.member_step2 hi hc0.2.2.1 hc0.2.2.2.2.2.1 hc0.2.2.2.2.2.2
/-- The member-sum step `scope_1079`. -/
theorem scope_1079.step {backend : MxxRuntime.BackendContext} {model : MxxRuntime.HashModel} {params : Params} {x_3 : Nat} {x_4 : Nat} {i_2 : Nat} {inputs : mxxMat2 × mxxMat2 × (Fin 50 → mxxMat2) × (Fin 50 → mxxMat2) × Unit} {outputs : mxxMat2 × mxxMat2 × Unit} (hi : i_2 + 2 < 50)
    (h : scope_1079 backend model params x_3 x_4 i_2 inputs outputs) :
    outputs = (inputs.1, inputs.2.1, ()) +
      (inputs.2.2.1 ⟨i_2 + 2, hi⟩, inputs.2.2.2.1 ⟨i_2 + 2, hi⟩, ()) := by
  obtain ⟨w_5_0, w_9_0, hc0⟩ := h
  exact LHProof.member_step2 hi hc0.2.2.1 hc0.2.2.2.2.2.1 hc0.2.2.2.2.2.2
/-- The member-sum step `scope_1080`. -/
theorem scope_1080.step {backend : MxxRuntime.BackendContext} {model : MxxRuntime.HashModel} {params : Params} {x_3 : Nat} {x_4 : Nat} {i_2 : Nat} {inputs : mxxMat2 × mxxMat2 × (Fin 50 → mxxMat2) × (Fin 50 → mxxMat2) × Unit} {outputs : mxxMat2 × mxxMat2 × Unit} (hi : i_2 + 2 < 50)
    (h : scope_1080 backend model params x_3 x_4 i_2 inputs outputs) :
    outputs = (inputs.1, inputs.2.1, ()) +
      (inputs.2.2.1 ⟨i_2 + 2, hi⟩, inputs.2.2.2.1 ⟨i_2 + 2, hi⟩, ()) := by
  obtain ⟨w_5_0, w_9_0, hc0⟩ := h
  exact LHProof.member_step2 hi hc0.2.2.1 hc0.2.2.2.2.2.1 hc0.2.2.2.2.2.2
/-- The member-sum step `scope_1081`. -/
theorem scope_1081.step {backend : MxxRuntime.BackendContext} {model : MxxRuntime.HashModel} {params : Params} {x_3 : Nat} {x_4 : Nat} {i_2 : Nat} {inputs : mxxMat2 × mxxMat2 × (Fin 50 → mxxMat2) × (Fin 50 → mxxMat2) × Unit} {outputs : mxxMat2 × mxxMat2 × Unit} (hi : i_2 + 2 < 50)
    (h : scope_1081 backend model params x_3 x_4 i_2 inputs outputs) :
    outputs = (inputs.1, inputs.2.1, ()) +
      (inputs.2.2.1 ⟨i_2 + 2, hi⟩, inputs.2.2.2.1 ⟨i_2 + 2, hi⟩, ()) := by
  obtain ⟨w_5_0, w_9_0, hc0⟩ := h
  exact LHProof.member_step2 hi hc0.2.2.1 hc0.2.2.2.2.2.1 hc0.2.2.2.2.2.2
/-- The member-sum step `scope_1082`. -/
theorem scope_1082.step {backend : MxxRuntime.BackendContext} {model : MxxRuntime.HashModel} {params : Params} {x_3 : Nat} {x_4 : Nat} {i_2 : Nat} {inputs : mxxMat2 × mxxMat2 × (Fin 50 → mxxMat2) × (Fin 50 → mxxMat2) × Unit} {outputs : mxxMat2 × mxxMat2 × Unit} (hi : i_2 + 2 < 50)
    (h : scope_1082 backend model params x_3 x_4 i_2 inputs outputs) :
    outputs = (inputs.1, inputs.2.1, ()) +
      (inputs.2.2.1 ⟨i_2 + 2, hi⟩, inputs.2.2.2.1 ⟨i_2 + 2, hi⟩, ()) := by
  obtain ⟨w_5_0, w_9_0, hc0⟩ := h
  exact LHProof.member_step2 hi hc0.2.2.1 hc0.2.2.2.2.2.1 hc0.2.2.2.2.2.2
/-- The member-sum step `scope_1083`. -/
theorem scope_1083.step {backend : MxxRuntime.BackendContext} {model : MxxRuntime.HashModel} {params : Params} {x_3 : Nat} {x_4 : Nat} {i_2 : Nat} {inputs : mxxMat2 × mxxMat2 × (Fin 50 → mxxMat2) × (Fin 50 → mxxMat2) × Unit} {outputs : mxxMat2 × mxxMat2 × Unit} (hi : i_2 + 2 < 50)
    (h : scope_1083 backend model params x_3 x_4 i_2 inputs outputs) :
    outputs = (inputs.1, inputs.2.1, ()) +
      (inputs.2.2.1 ⟨i_2 + 2, hi⟩, inputs.2.2.2.1 ⟨i_2 + 2, hi⟩, ()) := by
  obtain ⟨w_5_0, w_9_0, hc0⟩ := h
  exact LHProof.member_step2 hi hc0.2.2.1 hc0.2.2.2.2.2.1 hc0.2.2.2.2.2.2
/-- The member-sum step `scope_1084`. -/
theorem scope_1084.step {backend : MxxRuntime.BackendContext} {model : MxxRuntime.HashModel} {params : Params} {x_3 : Nat} {x_4 : Nat} {i_2 : Nat} {inputs : mxxMat2 × mxxMat2 × (Fin 50 → mxxMat2) × (Fin 50 → mxxMat2) × Unit} {outputs : mxxMat2 × mxxMat2 × Unit} (hi : i_2 + 2 < 50)
    (h : scope_1084 backend model params x_3 x_4 i_2 inputs outputs) :
    outputs = (inputs.1, inputs.2.1, ()) +
      (inputs.2.2.1 ⟨i_2 + 2, hi⟩, inputs.2.2.2.1 ⟨i_2 + 2, hi⟩, ()) := by
  obtain ⟨w_5_0, w_9_0, hc0⟩ := h
  exact LHProof.member_step2 hi hc0.2.2.1 hc0.2.2.2.2.2.1 hc0.2.2.2.2.2.2
/-- The member-sum step `scope_1085`. -/
theorem scope_1085.step {backend : MxxRuntime.BackendContext} {model : MxxRuntime.HashModel} {params : Params} {x_3 : Nat} {x_4 : Nat} {i_2 : Nat} {inputs : mxxMat2 × mxxMat2 × (Fin 50 → mxxMat2) × (Fin 50 → mxxMat2) × Unit} {outputs : mxxMat2 × mxxMat2 × Unit} (hi : i_2 + 2 < 50)
    (h : scope_1085 backend model params x_3 x_4 i_2 inputs outputs) :
    outputs = (inputs.1, inputs.2.1, ()) +
      (inputs.2.2.1 ⟨i_2 + 2, hi⟩, inputs.2.2.2.1 ⟨i_2 + 2, hi⟩, ()) := by
  obtain ⟨w_5_0, w_9_0, hc0⟩ := h
  exact LHProof.member_step2 hi hc0.2.2.1 hc0.2.2.2.2.2.1 hc0.2.2.2.2.2.2
/-- The member-sum step `scope_1086`. -/
theorem scope_1086.step {backend : MxxRuntime.BackendContext} {model : MxxRuntime.HashModel} {params : Params} {x_3 : Nat} {x_4 : Nat} {i_2 : Nat} {inputs : mxxMat2 × mxxMat2 × (Fin 50 → mxxMat2) × (Fin 50 → mxxMat2) × Unit} {outputs : mxxMat2 × mxxMat2 × Unit} (hi : i_2 + 2 < 50)
    (h : scope_1086 backend model params x_3 x_4 i_2 inputs outputs) :
    outputs = (inputs.1, inputs.2.1, ()) +
      (inputs.2.2.1 ⟨i_2 + 2, hi⟩, inputs.2.2.2.1 ⟨i_2 + 2, hi⟩, ()) := by
  obtain ⟨w_5_0, w_9_0, hc0⟩ := h
  exact LHProof.member_step2 hi hc0.2.2.1 hc0.2.2.2.2.2.1 hc0.2.2.2.2.2.2
/-- The member-sum step `scope_1087`. -/
theorem scope_1087.step {backend : MxxRuntime.BackendContext} {model : MxxRuntime.HashModel} {params : Params} {x_3 : Nat} {x_4 : Nat} {i_2 : Nat} {inputs : mxxMat2 × mxxMat2 × (Fin 50 → mxxMat2) × (Fin 50 → mxxMat2) × Unit} {outputs : mxxMat2 × mxxMat2 × Unit} (hi : i_2 + 2 < 50)
    (h : scope_1087 backend model params x_3 x_4 i_2 inputs outputs) :
    outputs = (inputs.1, inputs.2.1, ()) +
      (inputs.2.2.1 ⟨i_2 + 2, hi⟩, inputs.2.2.2.1 ⟨i_2 + 2, hi⟩, ()) := by
  obtain ⟨w_5_0, w_9_0, hc0⟩ := h
  exact LHProof.member_step2 hi hc0.2.2.1 hc0.2.2.2.2.2.1 hc0.2.2.2.2.2.2
/-- The member-sum step `scope_1088`. -/
theorem scope_1088.step {backend : MxxRuntime.BackendContext} {model : MxxRuntime.HashModel} {params : Params} {x_3 : Nat} {x_4 : Nat} {i_2 : Nat} {inputs : mxxMat2 × mxxMat2 × (Fin 50 → mxxMat2) × (Fin 50 → mxxMat2) × Unit} {outputs : mxxMat2 × mxxMat2 × Unit} (hi : i_2 + 2 < 50)
    (h : scope_1088 backend model params x_3 x_4 i_2 inputs outputs) :
    outputs = (inputs.1, inputs.2.1, ()) +
      (inputs.2.2.1 ⟨i_2 + 2, hi⟩, inputs.2.2.2.1 ⟨i_2 + 2, hi⟩, ()) := by
  obtain ⟨w_5_0, w_9_0, hc0⟩ := h
  exact LHProof.member_step2 hi hc0.2.2.1 hc0.2.2.2.2.2.1 hc0.2.2.2.2.2.2
/-- The member-sum step `scope_1089`. -/
theorem scope_1089.step {backend : MxxRuntime.BackendContext} {model : MxxRuntime.HashModel} {params : Params} {x_3 : Nat} {x_4 : Nat} {i_2 : Nat} {inputs : mxxMat2 × mxxMat2 × (Fin 50 → mxxMat2) × (Fin 50 → mxxMat2) × Unit} {outputs : mxxMat2 × mxxMat2 × Unit} (hi : i_2 + 2 < 50)
    (h : scope_1089 backend model params x_3 x_4 i_2 inputs outputs) :
    outputs = (inputs.1, inputs.2.1, ()) +
      (inputs.2.2.1 ⟨i_2 + 2, hi⟩, inputs.2.2.2.1 ⟨i_2 + 2, hi⟩, ()) := by
  obtain ⟨w_5_0, w_9_0, hc0⟩ := h
  exact LHProof.member_step2 hi hc0.2.2.1 hc0.2.2.2.2.2.1 hc0.2.2.2.2.2.2

end Stage_obfuscate
