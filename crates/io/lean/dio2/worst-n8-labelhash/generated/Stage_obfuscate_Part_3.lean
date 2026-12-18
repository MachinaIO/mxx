import Stage_obfuscate_Part_2
import MxxIR
import MxxRuntime

set_option maxRecDepth 16384
set_option maxHeartbeats 2000000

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

abbrev scope_1299.body (backend : MxxRuntime.BackendContext) (hashModel : MxxRuntime.HashModel) (params : Params) (i_0 : Nat) (i_1 : Nat) (i_2 : Nat) (inputs : (scope_1299.InputType)) (outputs : mxxMat1 × mxxMat1 × mxxMat1 × mxxMat1 × Unit) (witness : scope_1299.Witness) : Prop :=
  let _params := params
  let _backend := backend
  let w_0_0 : mxxMat1 := inputs.1
  let w_82_0 : mxxMat1 := inputs.2.1
  let w_86_0 : mxxMat1 := inputs.2.2.1
  let w_90_0 : mxxMat1 := inputs.2.2.2.1
  let w_2_0 : ByteArray := inputs.2.2.2.2.1
  let w_3_0 : Fin 176000 → Int := inputs.2.2.2.2.2.1
  let w_4_0 : Int := inputs.2.2.2.2.2.2.1
  let w_8_0 : Fin 176000 → Int := inputs.2.2.2.2.2.2.2.1
  let w_9_0 : Int := inputs.2.2.2.2.2.2.2.2.1
  let w_22_0 : ByteArray := inputs.2.2.2.2.2.2.2.2.2.1
  let w_24_0 : Fin 88000 → mxxMat1 := inputs.2.2.2.2.2.2.2.2.2.2.1
  let w_27_0 : Fin 88000 → mxxMat1 := inputs.2.2.2.2.2.2.2.2.2.2.2.1
  let w_54_0 : Fin 88000 → mxxMat1 := inputs.2.2.2.2.2.2.2.2.2.2.2.2.1
  let w_57_0 : Fin 88000 → mxxMat1 := inputs.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  let w_74_0 : Fin 8 → mxxMat1 := inputs.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  let w_75_0 : Fin 8 → mxxMat1 := inputs.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  let w_76_0 : Fin 8 → mxxMat1 := inputs.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  let w_77_0 : Fin 8 → mxxMat1 := inputs.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  let w_1_0 : mxxMat1 := (0 : mxxMat1)
  let w_5_0 : Int := ((2 * (Int.fdiv ((((((1 + (Int.ofNat i_2)) + (3000 * (Int.fdiv (44000) (5500)))) + ((125 * (Int.fdiv (44000) (5500))) * (Int.fdiv ((Int.fdiv ((Int.ofNat i_1)) (5))) (25)))) + ((25 * (Int.fdiv (44000) (5500))) * (Int.fmod ((Int.ofNat i_1)) (5)))) + ((Int.fdiv (44000) (5500)) * (Int.fmod ((Int.fdiv ((Int.ofNat i_1)) (5))) (25))))) (44000))) + (2 * (Int.fmod ((((((1 + (Int.ofNat i_2)) + (3000 * (Int.fdiv (44000) (5500)))) + ((125 * (Int.fdiv (44000) (5500))) * (Int.fdiv ((Int.fdiv ((Int.ofNat i_1)) (5))) (25)))) + ((25 * (Int.fdiv (44000) (5500))) * (Int.fmod ((Int.ofNat i_1)) (5)))) + ((Int.fdiv (44000) (5500)) * (Int.fmod ((Int.fdiv ((Int.ofNat i_1)) (5))) (25))))) (44000))))
  let w_6_0 : Int := (w_4_0 + w_5_0)
  let w_7_0 := witness.w_7_0
  let w_10_0 : Int := ((2 * (Int.fdiv ((((((1 + (Int.ofNat i_2)) + (3000 * (Int.fdiv (44000) (5500)))) + ((125 * (Int.fdiv (44000) (5500))) * (Int.fdiv ((Int.fdiv ((Int.ofNat i_1)) (5))) (25)))) + ((25 * (Int.fdiv (44000) (5500))) * (Int.fmod ((Int.ofNat i_1)) (5)))) + ((Int.fdiv (44000) (5500)) * (Int.fmod ((Int.fdiv ((Int.ofNat i_1)) (5))) (25))))) (44000))) + (2 * (Int.fmod ((((((1 + (Int.ofNat i_2)) + (3000 * (Int.fdiv (44000) (5500)))) + ((125 * (Int.fdiv (44000) (5500))) * (Int.fdiv ((Int.fdiv ((Int.ofNat i_1)) (5))) (25)))) + ((25 * (Int.fdiv (44000) (5500))) * (Int.fmod ((Int.ofNat i_1)) (5)))) + ((Int.fdiv (44000) (5500)) * (Int.fmod ((Int.fdiv ((Int.ofNat i_1)) (5))) (25))))) (44000))))
  let w_11_0 : Int := (w_9_0 + w_10_0)
  let w_12_0 := witness.w_12_0
  let w_13_0 := witness.w_13_0
  let w_13_1 := witness.w_13_1
  let w_14_0 := witness.w_14_0
  let w_15_0 := witness.w_15_0
  let w_16_0 : mxxMat2 := MxxRuntime.matrixAdd w_14_0 w_15_0
  let w_17_0 := witness.w_17_0
  let w_18_0 := witness.w_18_0
  let w_19_0 : mxxMat2 := MxxRuntime.matrixAdd w_17_0 w_18_0
  let w_20_0 := witness.w_20_0
  let w_20_1 := witness.w_20_1
  let w_21_0 := witness.w_21_0
  let w_23_0 := witness.w_23_0
  let w_25_0 : Int := ((2 * (Int.fdiv ((((((1 + (Int.ofNat i_2)) + (3000 * (Int.fdiv (44000) (5500)))) + ((125 * (Int.fdiv (44000) (5500))) * (Int.fdiv ((Int.fdiv ((Int.ofNat i_1)) (5))) (25)))) + ((25 * (Int.fdiv (44000) (5500))) * (Int.fmod ((Int.ofNat i_1)) (5)))) + ((Int.fdiv (44000) (5500)) * (Int.fmod ((Int.fdiv ((Int.ofNat i_1)) (5))) (25))))) (44000))) + (2 * (Int.fmod ((((((1 + (Int.ofNat i_2)) + (3000 * (Int.fdiv (44000) (5500)))) + ((125 * (Int.fdiv (44000) (5500))) * (Int.fdiv ((Int.fdiv ((Int.ofNat i_1)) (5))) (25)))) + ((25 * (Int.fdiv (44000) (5500))) * (Int.fmod ((Int.ofNat i_1)) (5)))) + ((Int.fdiv (44000) (5500)) * (Int.fmod ((Int.fdiv ((Int.ofNat i_1)) (5))) (25))))) (44000))))
  let w_26_0 := witness.w_26_0
  let w_28_0 := witness.w_28_0
  let w_29_0 := witness.w_29_0
  let w_30_0 := witness.w_30_0
  let w_31_0 := witness.w_31_0
  let w_31_1 := witness.w_31_1
  let w_32_0 := witness.w_32_0
  let w_33_0 := witness.w_33_0
  let w_34_0 : mxxMat2 := MxxRuntime.matrixAdd w_32_0 w_33_0
  let w_35_0 := witness.w_35_0
  let w_36_0 := witness.w_36_0
  let w_37_0 : mxxMat2 := MxxRuntime.matrixAdd w_35_0 w_36_0
  let w_38_0 := witness.w_38_0
  let w_38_1 := witness.w_38_1
  let w_39_0 := witness.w_39_0
  let w_40_0 := witness.w_40_0
  let w_41_0 := witness.w_41_0
  let w_42_0 := witness.w_42_0
  let w_43_0 := witness.w_43_0
  let w_43_1 := witness.w_43_1
  let w_43_2 := witness.w_43_2
  let w_43_3 := witness.w_43_3
  let w_44_0 := witness.w_44_0
  let w_44_1 := witness.w_44_1
  let w_45_0 := witness.w_45_0
  let w_46_0 := witness.w_46_0
  let w_47_0 : mxxMat2 := MxxRuntime.matrixAdd w_45_0 w_46_0
  let w_48_0 := witness.w_48_0
  let w_49_0 := witness.w_49_0
  let w_50_0 : mxxMat2 := MxxRuntime.matrixAdd w_48_0 w_49_0
  let w_51_0 := witness.w_51_0
  let w_51_1 := witness.w_51_1
  let w_52_0 := witness.w_52_0
  let w_53_0 := witness.w_53_0
  let w_55_0 : Int := ((2 * (Int.fdiv ((((((1 + (Int.ofNat i_2)) + (3000 * (Int.fdiv (44000) (5500)))) + ((125 * (Int.fdiv (44000) (5500))) * (Int.fdiv ((Int.fdiv ((Int.ofNat i_1)) (5))) (25)))) + ((25 * (Int.fdiv (44000) (5500))) * (Int.fmod ((Int.ofNat i_1)) (5)))) + ((Int.fdiv (44000) (5500)) * (Int.fmod ((Int.fdiv ((Int.ofNat i_1)) (5))) (25))))) (44000))) + (2 * (Int.fmod ((((((1 + (Int.ofNat i_2)) + (3000 * (Int.fdiv (44000) (5500)))) + ((125 * (Int.fdiv (44000) (5500))) * (Int.fdiv ((Int.fdiv ((Int.ofNat i_1)) (5))) (25)))) + ((25 * (Int.fdiv (44000) (5500))) * (Int.fmod ((Int.ofNat i_1)) (5)))) + ((Int.fdiv (44000) (5500)) * (Int.fmod ((Int.fdiv ((Int.ofNat i_1)) (5))) (25))))) (44000))))
  let w_56_0 := witness.w_56_0
  let w_58_0 := witness.w_58_0
  let w_59_0 := witness.w_59_0
  let w_60_0 := witness.w_60_0
  let w_61_0 := witness.w_61_0
  let w_61_1 := witness.w_61_1
  let w_62_0 := witness.w_62_0
  let w_63_0 := witness.w_63_0
  let w_64_0 : mxxMat2 := MxxRuntime.matrixAdd w_62_0 w_63_0
  let w_65_0 := witness.w_65_0
  let w_66_0 := witness.w_66_0
  let w_67_0 : mxxMat2 := MxxRuntime.matrixAdd w_65_0 w_66_0
  let w_68_0 := witness.w_68_0
  let w_68_1 := witness.w_68_1
  let w_69_0 := witness.w_69_0
  let w_70_0 := witness.w_70_0
  let w_71_0 := witness.w_71_0
  let w_72_0 := witness.w_72_0
  let w_73_0 := witness.w_73_0
  let w_73_1 := witness.w_73_1
  let w_73_2 := witness.w_73_2
  let w_73_3 := witness.w_73_3
  let w_78_0 := witness.w_78_0
  let w_78_1 := witness.w_78_1
  let w_78_2 := witness.w_78_2
  let w_78_3 := witness.w_78_3
  let w_79_0 : Int := (Int.fmod ((((((1 + (Int.ofNat i_2)) + (3000 * (Int.fdiv (44000) (5500)))) + ((125 * (Int.fdiv (44000) (5500))) * (Int.fdiv ((Int.fdiv ((Int.ofNat i_1)) (5))) (25)))) + ((25 * (Int.fdiv (44000) (5500))) * (Int.fmod ((Int.ofNat i_1)) (5)))) + ((Int.fdiv (44000) (5500)) * (Int.fmod ((Int.fdiv ((Int.ofNat i_1)) (5))) (25))))) (8))
  let w_80_0 : mxxMat1 := MxxRuntime.multiplyMonomial w_78_0 w_79_0
  let w_81_0 : mxxMat1 := MxxRuntime.matrixAdd w_0_0 w_80_0
  let w_83_0 : Int := (Int.fmod ((((((1 + (Int.ofNat i_2)) + (3000 * (Int.fdiv (44000) (5500)))) + ((125 * (Int.fdiv (44000) (5500))) * (Int.fdiv ((Int.fdiv ((Int.ofNat i_1)) (5))) (25)))) + ((25 * (Int.fdiv (44000) (5500))) * (Int.fmod ((Int.ofNat i_1)) (5)))) + ((Int.fdiv (44000) (5500)) * (Int.fmod ((Int.fdiv ((Int.ofNat i_1)) (5))) (25))))) (8))
  let w_84_0 : mxxMat1 := MxxRuntime.multiplyMonomial w_78_1 w_83_0
  let w_85_0 : mxxMat1 := MxxRuntime.matrixAdd w_82_0 w_84_0
  let w_87_0 : Int := (Int.fmod ((((((1 + (Int.ofNat i_2)) + (3000 * (Int.fdiv (44000) (5500)))) + ((125 * (Int.fdiv (44000) (5500))) * (Int.fdiv ((Int.fdiv ((Int.ofNat i_1)) (5))) (25)))) + ((25 * (Int.fdiv (44000) (5500))) * (Int.fmod ((Int.ofNat i_1)) (5)))) + ((Int.fdiv (44000) (5500)) * (Int.fmod ((Int.fdiv ((Int.ofNat i_1)) (5))) (25))))) (8))
  let w_88_0 : mxxMat1 := MxxRuntime.multiplyMonomial w_78_2 w_87_0
  let w_89_0 : mxxMat1 := MxxRuntime.matrixAdd w_86_0 w_88_0
  let w_91_0 : Int := (Int.fmod ((((((1 + (Int.ofNat i_2)) + (3000 * (Int.fdiv (44000) (5500)))) + ((125 * (Int.fdiv (44000) (5500))) * (Int.fdiv ((Int.fdiv ((Int.ofNat i_1)) (5))) (25)))) + ((25 * (Int.fdiv (44000) (5500))) * (Int.fmod ((Int.ofNat i_1)) (5)))) + ((Int.fdiv (44000) (5500)) * (Int.fmod ((Int.fdiv ((Int.ofNat i_1)) (5))) (25))))) (8))
  let w_92_0 : mxxMat1 := MxxRuntime.multiplyMonomial w_78_3 w_91_0
  let w_93_0 : mxxMat1 := MxxRuntime.matrixAdd w_90_0 w_92_0
  scope_1299.constraints_0 w_3_0 w_6_0 w_7_0 ∧
    scope_1299.constraints_1 backend hashModel params i_0 i_1 i_2 w_2_0 w_8_0 w_11_0 w_12_0 w_13_0 w_13_1 w_14_0 w_15_0 w_16_0 w_17_0 w_18_0 w_19_0 w_20_0 w_20_1 w_21_0 ∧
    scope_1299.constraints_2 w_24_0 w_27_0 w_20_0 w_23_0 w_25_0 w_26_0 w_28_0 ∧
    scope_1299.constraints_3 backend hashModel params i_0 i_1 i_2 w_22_0 w_20_1 w_21_0 w_23_0 w_26_0 w_28_0 w_29_0 w_30_0 w_31_0 w_31_1 w_32_0 w_33_0 w_34_0 w_35_0 w_36_0 w_37_0 w_38_0 w_38_1 w_39_0 ∧
    scope_1299.constraints_4 backend hashModel params i_0 i_1 i_2 w_2_0 w_8_0 w_9_0 w_22_0 w_24_0 w_27_0 w_7_0 w_38_0 w_38_1 w_39_0 w_40_0 w_41_0 w_42_0 w_43_0 w_43_1 w_43_2 w_43_3 w_44_0 w_44_1 w_45_0 w_46_0 w_47_0 w_48_0 w_49_0 w_50_0 w_51_0 w_51_1 ∧
    scope_1299.constraints_5 w_54_0 w_51_0 w_52_0 w_53_0 w_55_0 w_56_0 ∧
    scope_1299.constraints_6 backend hashModel params i_0 i_1 i_2 w_22_0 w_57_0 w_51_1 w_52_0 w_53_0 w_55_0 w_56_0 w_58_0 w_59_0 w_60_0 w_61_0 w_61_1 w_62_0 w_63_0 w_64_0 w_65_0 w_66_0 w_67_0 w_68_0 w_68_1 w_69_0 ∧
    scope_1299.constraints_7 backend hashModel params i_0 i_1 i_2 w_2_0 w_3_0 w_4_0 w_22_0 w_54_0 w_57_0 w_74_0 w_75_0 w_76_0 w_77_0 w_1_0 w_43_0 w_43_1 w_43_2 w_43_3 w_68_0 w_68_1 w_69_0 w_70_0 w_71_0 w_72_0 w_73_0 w_73_1 w_73_2 w_73_3 w_78_0 w_78_1 w_78_2 w_78_3 ∧
    scope_1299.constraints_8 w_81_0 w_85_0 w_89_0 w_93_0 outputs

def scope_1299 (backend : MxxRuntime.BackendContext) (hashModel : MxxRuntime.HashModel) (params : Params) (i_0 : Nat) (i_1 : Nat) (i_2 : Nat) (inputs : (scope_1299.InputType)) (outputs : mxxMat1 × mxxMat1 × mxxMat1 × mxxMat1 × Unit) : Prop :=
  ∃ witness : scope_1299.Witness,
    scope_1299.body backend hashModel params i_0 i_1 i_2 inputs outputs witness

abbrev parallel_parallel_generatedRoot_100_195.InputType : Type :=
  (Fin 1 → mxxMat0) × (Fin 1 → MxxRuntime.TrapdoorValue (mxxMat0) Unit) × mxxMat1 × ByteArray × ByteArray × mxxMat1 × (Fin 7 → mxxMat1) × (Fin 7 → mxxMat1) × (Fin 7 → mxxMat1) × (Fin 7 → mxxMat1) × mxxMat1 × mxxMat1 × (Fin 35200 → Int) × Int × (Fin 35200 → Int) × Int × ByteArray × (Fin 17600 → mxxMat1) × (Fin 17600 → mxxMat1) × (Fin 17600 → mxxMat1) × (Fin 17600 → mxxMat1) × (Fin 8 → mxxMat1) × (Fin 8 → mxxMat1) × (Fin 8 → mxxMat1) × (Fin 8 → mxxMat1) × (Fin 8 → mxxMat1) × (Fin 8 → mxxMat1) × (Fin 8 → mxxMat1) × (Fin 8 → mxxMat1) × (Fin 176000 → Int) × Int × (Fin 176000 → Int) × Int × (Fin 88000 → mxxMat1) × (Fin 88000 → mxxMat1) × (Fin 88000 → mxxMat1) × (Fin 88000 → mxxMat1) × (Fin 8 → mxxMat1) × (Fin 8 → mxxMat1) × (Fin 8 → mxxMat1) × (Fin 8 → mxxMat1) × Unit

set_option genInjectivity false in
set_option genSizeOf false in
structure parallel_parallel_generatedRoot_100_195.Witness where
  w_1_0 : mxxMat0
  w_3_0 : MxxRuntime.TrapdoorValue (mxxMat0) Unit
  w_6_0 : mxxMat1
  w_7_0 : mxxMat2
  w_21_0 : mxxMat1
  w_22_0 : mxxMat1
  w_23_0 : mxxMat9
  w_24_0 : mxxMat1
  w_25_0 : mxxMat1
  w_26_0 : mxxMat9
  w_27_0 : mxxMat9
  w_28_0 : mxxMat8
  w_29_0 : mxxMat8
  w_31_0 : mxxMat10
  w_32_0 : mxxMat10
  w_47_0 : mxxMat1
  w_47_1 : mxxMat1
  w_47_2 : mxxMat1
  w_47_3 : mxxMat1
  w_48_0 : mxxMat1
  w_49_0 : mxxMat1
  w_50_0 : mxxMat1
  w_51_0 : mxxMat1
  w_52_0 : mxxMat1
  w_53_0 : mxxMat1
  w_56_0 : mxxMat3
  w_57_0 : mxxMat4
  w_58_0 : mxxMat4
  w_67_0 : Int
  w_72_0 : Int
  w_73_0 : Fin 50 → mxxMat2
  w_73_1 : Fin 50 → mxxMat2
  w_74_0 : mxxMat2
  w_75_0 : mxxMat2
  w_77_0 : mxxMat2
  w_78_0 : mxxMat2
  w_80_0 : mxxMat2
  w_80_1 : mxxMat2
  w_81_0 : mxxMat1
  w_83_0 : mxxMat1
  w_86_0 : mxxMat1
  w_88_0 : mxxMat1
  w_89_0 : mxxMat1
  w_90_0 : mxxMat1
  w_91_0 : Fin 50 → mxxMat2
  w_91_1 : Fin 50 → mxxMat2
  w_92_0 : mxxMat2
  w_93_0 : mxxMat2
  w_95_0 : mxxMat2
  w_96_0 : mxxMat2
  w_98_0 : mxxMat2
  w_98_1 : mxxMat2
  w_99_0 : mxxMat1
  w_100_0 : mxxMat1
  w_101_0 : mxxMat1
  w_102_0 : mxxMat1
  w_103_0 : mxxMat1
  w_103_1 : mxxMat1
  w_103_2 : mxxMat1
  w_103_3 : mxxMat1
  w_104_0 : Fin 50 → mxxMat2
  w_104_1 : Fin 50 → mxxMat2
  w_105_0 : mxxMat2
  w_106_0 : mxxMat2
  w_108_0 : mxxMat2
  w_109_0 : mxxMat2
  w_111_0 : mxxMat2
  w_111_1 : mxxMat2
  w_112_0 : mxxMat1
  w_113_0 : mxxMat1
  w_116_0 : mxxMat1
  w_118_0 : mxxMat1
  w_119_0 : mxxMat1
  w_120_0 : mxxMat1
  w_121_0 : Fin 50 → mxxMat2
  w_121_1 : Fin 50 → mxxMat2
  w_122_0 : mxxMat2
  w_123_0 : mxxMat2
  w_125_0 : mxxMat2
  w_126_0 : mxxMat2
  w_128_0 : mxxMat2
  w_128_1 : mxxMat2
  w_129_0 : mxxMat1
  w_130_0 : mxxMat1
  w_131_0 : mxxMat1
  w_132_0 : mxxMat1
  w_133_0 : mxxMat1
  w_133_1 : mxxMat1
  w_133_2 : mxxMat1
  w_133_3 : mxxMat1
  w_138_0 : mxxMat1
  w_138_1 : mxxMat1
  w_138_2 : mxxMat1
  w_138_3 : mxxMat1
  w_143_0 : mxxMat1
  w_143_1 : mxxMat1
  w_143_2 : mxxMat1
  w_143_3 : mxxMat1
  w_152_0 : mxxMat1
  w_152_1 : mxxMat1
  w_152_2 : mxxMat1
  w_152_3 : mxxMat1
  w_153_0 : mxxMat1
  w_154_0 : mxxMat1
  w_155_0 : mxxMat11
  w_156_0 : mxxMat11
  w_159_0 : mxxMat4
  w_160_0 : mxxMat4
  w_168_0 : Int
  w_173_0 : Int
  w_174_0 : Fin 50 → mxxMat2
  w_174_1 : Fin 50 → mxxMat2
  w_175_0 : mxxMat2
  w_176_0 : mxxMat2
  w_178_0 : mxxMat2
  w_179_0 : mxxMat2
  w_181_0 : mxxMat2
  w_181_1 : mxxMat2
  w_182_0 : mxxMat1
  w_183_0 : mxxMat1
  w_186_0 : mxxMat1
  w_188_0 : mxxMat1
  w_189_0 : mxxMat1
  w_190_0 : mxxMat1
  w_191_0 : Fin 50 → mxxMat2
  w_191_1 : Fin 50 → mxxMat2
  w_192_0 : mxxMat2
  w_193_0 : mxxMat2
  w_195_0 : mxxMat2
  w_196_0 : mxxMat2
  w_198_0 : mxxMat2
  w_198_1 : mxxMat2
  w_199_0 : mxxMat1
  w_200_0 : mxxMat1
  w_201_0 : mxxMat1
  w_202_0 : mxxMat1
  w_203_0 : mxxMat1
  w_203_1 : mxxMat1
  w_203_2 : mxxMat1
  w_203_3 : mxxMat1
  w_204_0 : Fin 50 → mxxMat2
  w_204_1 : Fin 50 → mxxMat2
  w_205_0 : mxxMat2
  w_206_0 : mxxMat2
  w_208_0 : mxxMat2
  w_209_0 : mxxMat2
  w_211_0 : mxxMat2
  w_211_1 : mxxMat2
  w_212_0 : mxxMat1
  w_213_0 : mxxMat1
  w_216_0 : mxxMat1
  w_218_0 : mxxMat1
  w_219_0 : mxxMat1
  w_220_0 : mxxMat1
  w_221_0 : Fin 50 → mxxMat2
  w_221_1 : Fin 50 → mxxMat2
  w_222_0 : mxxMat2
  w_223_0 : mxxMat2
  w_225_0 : mxxMat2
  w_226_0 : mxxMat2
  w_228_0 : mxxMat2
  w_228_1 : mxxMat2
  w_229_0 : mxxMat1
  w_230_0 : mxxMat1
  w_231_0 : mxxMat1
  w_232_0 : mxxMat1
  w_233_0 : mxxMat1
  w_233_1 : mxxMat1
  w_233_2 : mxxMat1
  w_233_3 : mxxMat1
  w_238_0 : mxxMat1
  w_238_1 : mxxMat1
  w_238_2 : mxxMat1
  w_238_3 : mxxMat1
  w_247_0 : mxxMat1
  w_247_1 : mxxMat1
  w_247_2 : mxxMat1
  w_247_3 : mxxMat1
  w_250_0 : mxxMat3
  w_251_0 : mxxMat4
  w_252_0 : mxxMat4
  w_255_0 : mxxMat1
  w_256_0 : mxxMat2
  w_258_0 : mxxMat1
  w_259_0 : mxxMat1
  w_260_0 : mxxMat1
  w_268_0 : mxxMat8
  w_269_0 : mxxMat7

abbrev parallel_parallel_generatedRoot_100_195.constraints_21 (backend : MxxRuntime.BackendContext) (w_1_0 : mxxMat0) (w_3_0 : MxxRuntime.TrapdoorValue (mxxMat0) Unit) (w_268_0 : mxxMat8) (w_269_0 : mxxMat7) (outputs : mxxMat7) : Prop :=
  MxxRuntime.preimageRunsDispatched backend w_1_0 w_3_0 w_268_0 (Int.toNat (22011706)) w_269_0 ∧
  outputs = w_269_0

abbrev parallel_parallel_generatedRoot_100_195.constraints_20 (backend : MxxRuntime.BackendContext) (hashModel : MxxRuntime.HashModel) (params : Params) (i_0 : Nat) (i_1 : Nat) (w_5_0 : ByteArray) (w_46_0 : mxxMat1) (w_82_0 : ByteArray) (w_164_0 : Fin 176000 → Int) (w_165_0 : Int) (w_169_0 : Fin 176000 → Int) (w_170_0 : Int) (w_184_0 : Fin 88000 → mxxMat1) (w_187_0 : Fin 88000 → mxxMat1) (w_214_0 : Fin 88000 → mxxMat1) (w_217_0 : Fin 88000 → mxxMat1) (w_234_0 : Fin 8 → mxxMat1) (w_235_0 : Fin 8 → mxxMat1) (w_236_0 : Fin 8 → mxxMat1) (w_237_0 : Fin 8 → mxxMat1) (w_18_0 : Int) (w_38_0 : Int) (w_47_3 : mxxMat1) (w_240_0 : mxxMat1) (w_242_0 : mxxMat1) (w_244_0 : mxxMat1) (w_246_0 : mxxMat1) (w_247_0 : mxxMat1) (w_247_1 : mxxMat1) (w_247_2 : mxxMat1) (w_247_3 : mxxMat1) (w_249_0 : mxxMat3) (w_250_0 : mxxMat3) (w_251_0 : mxxMat4) (w_252_0 : mxxMat4) (w_254_0 : mxxMat3) (w_255_0 : mxxMat1) (w_256_0 : mxxMat2) (w_258_0 : mxxMat1) (w_259_0 : mxxMat1) (w_260_0 : mxxMat1) (w_267_0 : mxxMat3) (w_268_0 : mxxMat8) : Prop :=
  (25) ≠ 0 ∧
  (5500) ≠ 0 ∧
  (5) ≠ 0 ∧
  (5500) ≠ 0 ∧
  (5) ≠ 0 ∧
  (25) ≠ 0 ∧
  (8) ≠ 0 ∧
  (5500) ≠ 0 ∧
  0 ≤ ((-1 + (Int.fdiv (44000) (5500)))) ∧
  MxxIR.IterRuns (fun (i : Nat) (current next : mxxMat1 × mxxMat1 × mxxMat1 × mxxMat1 × Unit) => scope_1299 backend hashModel params i_0 i_1 i (current.1, (current.2.1, (current.2.2.1, (current.2.2.2.1, (w_5_0, (w_164_0, (w_165_0, (w_169_0, (w_170_0, (w_82_0, (w_184_0, (w_187_0, (w_214_0, (w_217_0, (w_234_0, (w_235_0, (w_236_0, (w_237_0, ())))))))))))))))))) next) (Int.toNat ((-1 + (Int.fdiv (44000) (5500))))) (w_240_0, (w_242_0, (w_244_0, (w_246_0, ())))) (w_247_0, (w_247_1, (w_247_2, (w_247_3, ())))) ∧
  0 ≤ (0) ∧
  (0) ≤ 4294967295 ∧
  MxxRuntime.centeredRebaseRuns w_249_0 w_250_0 ∧
  MxxRuntime.gadgetDecomposeRuns backend 4096 25 w_250_0 w_251_0 ∧
  MxxRuntime.compactCenteredRebaseRuns 2048 w_251_0 w_252_0 ∧
  (2) ≠ 0 ∧
  MxxRuntime.hashSample (hashModel) ([114, 110, 115, 45, 98, 103, 103, 47, 114, 111, 111, 116, 45, 105, 110, 112, 117, 116, 47, 100, 105, 111, 50, 47, 108, 97, 98, 101, 108, 45, 48]) ([.bytes [109, 101, 109, 98, 101, 114], .integer (1), .bytes [100, 111, 109, 97, 105, 110], .u64Le ((Int.fdiv ((Int.ofNat i_0)) (2))), .bytes [99, 111, 109, 112, 111, 110, 101, 110, 116], .u64Le (3)]) (w_5_0) w_255_0 ∧
  MxxRuntime.concatColumns w_46_0 w_255_0 w_256_0 ∧
  0 ≤ w_38_0 ∧
  w_38_0 < 2 ∧
  2 = 2 ∧
  MxxRuntime.select w_38_0 [w_47_3, w_46_0] w_258_0 ∧
  0 ≤ w_38_0 ∧
  w_38_0 < 2 ∧
  2 = 2 ∧
  MxxRuntime.select w_38_0 [w_255_0, w_255_0] w_259_0 ∧
  0 ≤ w_18_0 ∧
  w_18_0 < 2 ∧
  2 = 2 ∧
  MxxRuntime.select w_18_0 [w_258_0, w_259_0] w_260_0 ∧
  MxxRuntime.concatRows w_254_0 w_267_0 w_268_0 ∧
  0 ≤ (22011706)

abbrev parallel_parallel_generatedRoot_100_195.constraints_19  : Prop :=
  (5500) ≠ 0 ∧
  (5) ≠ 0 ∧
  (25) ≠ 0 ∧
  (5500) ≠ 0 ∧
  (5) ≠ 0 ∧
  (5500) ≠ 0 ∧
  (5) ≠ 0 ∧
  (25) ≠ 0 ∧
  (8) ≠ 0 ∧
  (5500) ≠ 0 ∧
  (5500) ≠ 0 ∧
  (5) ≠ 0 ∧
  (25) ≠ 0 ∧
  (5500) ≠ 0 ∧
  (5) ≠ 0 ∧
  (5500) ≠ 0 ∧
  (5) ≠ 0 ∧
  (25) ≠ 0 ∧
  (8) ≠ 0 ∧
  (5500) ≠ 0 ∧
  (5500) ≠ 0 ∧
  (5) ≠ 0 ∧
  (25) ≠ 0 ∧
  (5500) ≠ 0 ∧
  (5) ≠ 0 ∧
  (5500) ≠ 0 ∧
  (5) ≠ 0 ∧
  (25) ≠ 0 ∧
  (8) ≠ 0 ∧
  (5500) ≠ 0 ∧
  (5500) ≠ 0 ∧
  (5) ≠ 0

abbrev parallel_parallel_generatedRoot_100_195.constraints_18 (backend : MxxRuntime.BackendContext) (hashModel : MxxRuntime.HashModel) (params : Params) (i_0 : Nat) (i_1 : Nat) (w_5_0 : ByteArray) (w_82_0 : ByteArray) (w_164_0 : Fin 176000 → Int) (w_165_0 : Int) (w_214_0 : Fin 88000 → mxxMat1) (w_217_0 : Fin 88000 → mxxMat1) (w_234_0 : Fin 8 → mxxMat1) (w_235_0 : Fin 8 → mxxMat1) (w_236_0 : Fin 8 → mxxMat1) (w_237_0 : Fin 8 → mxxMat1) (w_163_0 : mxxMat1) (w_203_0 : mxxMat1) (w_203_1 : mxxMat1) (w_203_2 : mxxMat1) (w_203_3 : mxxMat1) (w_228_0 : mxxMat2) (w_228_1 : mxxMat2) (w_229_0 : mxxMat1) (w_230_0 : mxxMat1) (w_231_0 : mxxMat1) (w_232_0 : mxxMat1) (w_233_0 : mxxMat1) (w_233_1 : mxxMat1) (w_233_2 : mxxMat1) (w_233_3 : mxxMat1) (w_238_0 : mxxMat1) (w_238_1 : mxxMat1) (w_238_2 : mxxMat1) (w_238_3 : mxxMat1) : Prop :=
  0 < 1 ∧
  1 ≤ 1 ∧
  0 ≤ 0 ∧
  0 < 25 ∧
  25 ≤ 50 ∧
  MxxRuntime.sliceMatrix w_228_0 0 1 0 25 w_229_0 ∧
  0 ≤ 0 ∧
  0 < 1 ∧
  1 ≤ 1 ∧
  0 ≤ 25 ∧
  25 < 50 ∧
  50 ≤ 50 ∧
  MxxRuntime.sliceMatrix w_228_0 0 1 25 50 w_230_0 ∧
  0 ≤ 0 ∧
  0 < 1 ∧
  1 ≤ 1 ∧
  0 ≤ 0 ∧
  0 < 25 ∧
  25 ≤ 50 ∧
  MxxRuntime.sliceMatrix w_228_1 0 1 0 25 w_231_0 ∧
  0 ≤ 0 ∧
  0 < 1 ∧
  1 ≤ 1 ∧
  0 ≤ 25 ∧
  25 < 50 ∧
  50 ≤ 50 ∧
  MxxRuntime.sliceMatrix w_228_1 0 1 25 50 w_232_0 ∧
  0 ≤ (1) ∧
  MxxIR.IterRuns (fun (i : Nat) (current next : mxxMat1 × mxxMat1 × mxxMat1 × mxxMat1 × Unit) => scope_1297 backend hashModel params i_0 i_1 i (current.1, (current.2.1, (current.2.2.1, (current.2.2.2.1, (w_5_0, (w_164_0, (w_165_0, (w_203_0, (w_203_1, (w_203_2, (w_203_3, (w_82_0, (w_214_0, (w_217_0, ())))))))))))))) next) (Int.toNat (1)) (w_229_0, (w_230_0, (w_231_0, (w_232_0, ())))) (w_233_0, (w_233_1, (w_233_2, (w_233_3, ())))) ∧
  0 ≤ (8) ∧
  MxxIR.IterRuns (fun (i : Nat) (current next : mxxMat1 × mxxMat1 × mxxMat1 × mxxMat1 × Unit) => scope_1298 backend hashModel params i_0 i_1 i (current.1, (current.2.1, (current.2.2.1, (current.2.2.2.1, (w_5_0, (w_233_0, (w_234_0, (w_235_0, (w_233_1, (w_236_0, (w_237_0, (w_233_2, (w_233_3, ()))))))))))))) next) (Int.toNat (8)) (w_163_0, (w_163_0, (w_163_0, (w_163_0, ())))) (w_238_0, (w_238_1, (w_238_2, (w_238_3, ())))) ∧
  (5500) ≠ 0

abbrev parallel_parallel_generatedRoot_100_195.constraints_17 (backend : MxxRuntime.BackendContext) (hashModel : MxxRuntime.HashModel) (params : Params) (i_0 : Nat) (i_1 : Nat) (w_82_0 : ByteArray) (w_214_0 : Fin 88000 → mxxMat1) (w_217_0 : Fin 88000 → mxxMat1) (w_211_1 : mxxMat2) (w_212_0 : mxxMat1) (w_213_0 : mxxMat1) (w_215_0 : Int) (w_216_0 : mxxMat1) (w_218_0 : mxxMat1) (w_219_0 : mxxMat1) (w_220_0 : mxxMat1) (w_221_0 : Fin 50 → mxxMat2) (w_221_1 : Fin 50 → mxxMat2) (w_222_0 : mxxMat2) (w_223_0 : mxxMat2) (w_224_0 : mxxMat2) (w_225_0 : mxxMat2) (w_226_0 : mxxMat2) (w_227_0 : mxxMat2) (w_228_0 : mxxMat2) (w_228_1 : mxxMat2) : Prop :=
  (5) ≠ 0 ∧
  (25) ≠ 0 ∧
  (44000) ≠ 0 ∧
  0 ≤ w_215_0 ∧
  w_215_0 < 88000 ∧
  MxxRuntime.familyGetDynamic w_214_0 w_215_0 w_216_0 ∧
  0 ≤ w_215_0 ∧
  w_215_0 < 88000 ∧
  MxxRuntime.familyGetDynamic w_217_0 w_215_0 w_218_0 ∧
  0 ≤ 0 ∧
  0 < 1 ∧
  1 ≤ 1 ∧
  0 ≤ 0 ∧
  0 < 25 ∧
  25 ≤ 50 ∧
  MxxRuntime.sliceMatrix w_211_1 0 1 0 25 w_219_0 ∧
  0 ≤ 0 ∧
  0 < 1 ∧
  1 ≤ 1 ∧
  0 ≤ 25 ∧
  25 < 50 ∧
  50 ≤ 50 ∧
  MxxRuntime.sliceMatrix w_211_1 0 1 25 50 w_220_0 ∧
  (50) = 50 ∧
  (∀ i : Fin 50, scope_636 backend hashModel params i_0 i_1 i (w_212_0, (w_82_0, (w_213_0, (w_216_0, (w_218_0, (w_219_0, (w_220_0, ()))))))) ((w_221_0 i), ((w_221_1 i), ()))) ∧
  MxxRuntime.familyGetStatic w_221_0 (0) w_222_0 ∧
  MxxRuntime.familyGetStatic w_221_0 (1) w_223_0 ∧
  MxxRuntime.familyGetStatic w_221_1 (0) w_225_0 ∧
  MxxRuntime.familyGetStatic w_221_1 (1) w_226_0 ∧
  0 ≤ (48) ∧
  MxxIR.IterRuns (fun (i : Nat) (current next : mxxMat2 × mxxMat2 × Unit) => scope_1296 backend hashModel params i_0 i_1 i (current.1, (current.2.1, (w_221_0, (w_221_1, ())))) next) (Int.toNat (48)) (w_224_0, (w_227_0, ())) (w_228_0, (w_228_1, ())) ∧
  0 ≤ 0

abbrev parallel_parallel_generatedRoot_100_195.constraints_16 (backend : MxxRuntime.BackendContext) (hashModel : MxxRuntime.HashModel) (params : Params) (i_0 : Nat) (i_1 : Nat) (w_204_0 : Fin 50 → mxxMat2) (w_204_1 : Fin 50 → mxxMat2) (w_207_0 : mxxMat2) (w_210_0 : mxxMat2) (w_211_0 : mxxMat2) (w_211_1 : mxxMat2) (w_212_0 : mxxMat1) (w_213_0 : mxxMat1) : Prop :=
  MxxIR.IterRuns (fun (i : Nat) (current next : mxxMat2 × mxxMat2 × Unit) => scope_1295 backend hashModel params i_0 i_1 i (current.1, (current.2.1, (w_204_0, (w_204_1, ())))) next) (Int.toNat (48)) (w_207_0, (w_210_0, ())) (w_211_0, (w_211_1, ())) ∧
  0 ≤ 0 ∧
  0 < 1 ∧
  1 ≤ 1 ∧
  0 ≤ 0 ∧
  0 < 25 ∧
  25 ≤ 50 ∧
  MxxRuntime.sliceMatrix w_211_0 0 1 0 25 w_212_0 ∧
  0 ≤ 0 ∧
  0 < 1 ∧
  1 ≤ 1 ∧
  0 ≤ 25 ∧
  25 < 50 ∧
  50 ≤ 50 ∧
  MxxRuntime.sliceMatrix w_211_0 0 1 25 50 w_213_0 ∧
  (5500) ≠ 0 ∧
  (5500) ≠ 0 ∧
  (5) ≠ 0 ∧
  (25) ≠ 0 ∧
  (5500) ≠ 0 ∧
  (5) ≠ 0 ∧
  (5500) ≠ 0 ∧
  (5) ≠ 0 ∧
  (25) ≠ 0 ∧
  (44000) ≠ 0 ∧
  (5500) ≠ 0 ∧
  (5500) ≠ 0 ∧
  (5) ≠ 0 ∧
  (25) ≠ 0 ∧
  (5500) ≠ 0 ∧
  (5) ≠ 0 ∧
  (5500) ≠ 0

abbrev parallel_parallel_generatedRoot_100_195.constraints_15 (backend : MxxRuntime.BackendContext) (hashModel : MxxRuntime.HashModel) (params : Params) (i_0 : Nat) (i_1 : Nat) (w_5_0 : ByteArray) (w_82_0 : ByteArray) (w_169_0 : Fin 176000 → Int) (w_170_0 : Int) (w_184_0 : Fin 88000 → mxxMat1) (w_187_0 : Fin 88000 → mxxMat1) (w_168_0 : Int) (w_198_0 : mxxMat2) (w_198_1 : mxxMat2) (w_199_0 : mxxMat1) (w_200_0 : mxxMat1) (w_201_0 : mxxMat1) (w_202_0 : mxxMat1) (w_203_0 : mxxMat1) (w_203_1 : mxxMat1) (w_203_2 : mxxMat1) (w_203_3 : mxxMat1) (w_204_0 : Fin 50 → mxxMat2) (w_204_1 : Fin 50 → mxxMat2) (w_205_0 : mxxMat2) (w_206_0 : mxxMat2) (w_208_0 : mxxMat2) (w_209_0 : mxxMat2) : Prop :=
  25 ≤ 50 ∧
  MxxRuntime.sliceMatrix w_198_0 0 1 0 25 w_199_0 ∧
  0 ≤ 0 ∧
  0 < 1 ∧
  1 ≤ 1 ∧
  0 ≤ 25 ∧
  25 < 50 ∧
  50 ≤ 50 ∧
  MxxRuntime.sliceMatrix w_198_0 0 1 25 50 w_200_0 ∧
  0 ≤ 0 ∧
  0 < 1 ∧
  1 ≤ 1 ∧
  0 ≤ 0 ∧
  0 < 25 ∧
  25 ≤ 50 ∧
  MxxRuntime.sliceMatrix w_198_1 0 1 0 25 w_201_0 ∧
  0 ≤ 0 ∧
  0 < 1 ∧
  1 ≤ 1 ∧
  0 ≤ 25 ∧
  25 < 50 ∧
  50 ≤ 50 ∧
  MxxRuntime.sliceMatrix w_198_1 0 1 25 50 w_202_0 ∧
  0 ≤ (1) ∧
  MxxIR.IterRuns (fun (i : Nat) (current next : mxxMat1 × mxxMat1 × mxxMat1 × mxxMat1 × Unit) => scope_1294 backend hashModel params i_0 i_1 i (current.1, (current.2.1, (current.2.2.1, (current.2.2.2.1, (w_5_0, (w_169_0, (w_170_0, (w_82_0, (w_184_0, (w_187_0, ())))))))))) next) (Int.toNat (1)) (w_199_0, (w_200_0, (w_201_0, (w_202_0, ())))) (w_203_0, (w_203_1, (w_203_2, (w_203_3, ())))) ∧
  (50) = 50 ∧
  (∀ i : Fin 50, scope_635 backend hashModel params i_0 i_1 i (w_5_0, (w_168_0, (w_203_0, (w_203_1, (w_203_2, (w_203_3, ())))))) ((w_204_0 i), ((w_204_1 i), ()))) ∧
  MxxRuntime.familyGetStatic w_204_0 (0) w_205_0 ∧
  MxxRuntime.familyGetStatic w_204_0 (1) w_206_0 ∧
  MxxRuntime.familyGetStatic w_204_1 (0) w_208_0 ∧
  MxxRuntime.familyGetStatic w_204_1 (1) w_209_0 ∧
  0 ≤ (48)

abbrev parallel_parallel_generatedRoot_100_195.constraints_14 (backend : MxxRuntime.BackendContext) (hashModel : MxxRuntime.HashModel) (params : Params) (i_0 : Nat) (i_1 : Nat) (w_82_0 : ByteArray) (w_184_0 : Fin 88000 → mxxMat1) (w_187_0 : Fin 88000 → mxxMat1) (w_181_1 : mxxMat2) (w_182_0 : mxxMat1) (w_183_0 : mxxMat1) (w_185_0 : Int) (w_186_0 : mxxMat1) (w_188_0 : mxxMat1) (w_189_0 : mxxMat1) (w_190_0 : mxxMat1) (w_191_0 : Fin 50 → mxxMat2) (w_191_1 : Fin 50 → mxxMat2) (w_192_0 : mxxMat2) (w_193_0 : mxxMat2) (w_194_0 : mxxMat2) (w_195_0 : mxxMat2) (w_196_0 : mxxMat2) (w_197_0 : mxxMat2) (w_198_0 : mxxMat2) (w_198_1 : mxxMat2) : Prop :=
  w_185_0 < 88000 ∧
  MxxRuntime.familyGetDynamic w_184_0 w_185_0 w_186_0 ∧
  0 ≤ w_185_0 ∧
  w_185_0 < 88000 ∧
  MxxRuntime.familyGetDynamic w_187_0 w_185_0 w_188_0 ∧
  0 ≤ 0 ∧
  0 < 1 ∧
  1 ≤ 1 ∧
  0 ≤ 0 ∧
  0 < 25 ∧
  25 ≤ 50 ∧
  MxxRuntime.sliceMatrix w_181_1 0 1 0 25 w_189_0 ∧
  0 ≤ 0 ∧
  0 < 1 ∧
  1 ≤ 1 ∧
  0 ≤ 25 ∧
  25 < 50 ∧
  50 ≤ 50 ∧
  MxxRuntime.sliceMatrix w_181_1 0 1 25 50 w_190_0 ∧
  (50) = 50 ∧
  (∀ i : Fin 50, scope_634 backend hashModel params i_0 i_1 i (w_182_0, (w_82_0, (w_183_0, (w_186_0, (w_188_0, (w_189_0, (w_190_0, ()))))))) ((w_191_0 i), ((w_191_1 i), ()))) ∧
  MxxRuntime.familyGetStatic w_191_0 (0) w_192_0 ∧
  MxxRuntime.familyGetStatic w_191_0 (1) w_193_0 ∧
  MxxRuntime.familyGetStatic w_191_1 (0) w_195_0 ∧
  MxxRuntime.familyGetStatic w_191_1 (1) w_196_0 ∧
  0 ≤ (48) ∧
  MxxIR.IterRuns (fun (i : Nat) (current next : mxxMat2 × mxxMat2 × Unit) => scope_1293 backend hashModel params i_0 i_1 i (current.1, (current.2.1, (w_191_0, (w_191_1, ())))) next) (Int.toNat (48)) (w_194_0, (w_197_0, ())) (w_198_0, (w_198_1, ())) ∧
  0 ≤ 0 ∧
  0 < 1 ∧
  1 ≤ 1 ∧
  0 ≤ 0 ∧
  0 < 25

abbrev parallel_parallel_generatedRoot_100_195.constraints_13 (w_181_0 : mxxMat2) (w_182_0 : mxxMat1) (w_183_0 : mxxMat1) (w_185_0 : Int) : Prop :=
  0 ≤ 0 ∧
  0 < 25 ∧
  25 ≤ 50 ∧
  MxxRuntime.sliceMatrix w_181_0 0 1 0 25 w_182_0 ∧
  0 ≤ 0 ∧
  0 < 1 ∧
  1 ≤ 1 ∧
  0 ≤ 25 ∧
  25 < 50 ∧
  50 ≤ 50 ∧
  MxxRuntime.sliceMatrix w_181_0 0 1 25 50 w_183_0 ∧
  (5500) ≠ 0 ∧
  (5500) ≠ 0 ∧
  (5) ≠ 0 ∧
  (25) ≠ 0 ∧
  (5500) ≠ 0 ∧
  (5) ≠ 0 ∧
  (5500) ≠ 0 ∧
  (5) ≠ 0 ∧
  (25) ≠ 0 ∧
  (44000) ≠ 0 ∧
  (5500) ≠ 0 ∧
  (5500) ≠ 0 ∧
  (5) ≠ 0 ∧
  (25) ≠ 0 ∧
  (5500) ≠ 0 ∧
  (5) ≠ 0 ∧
  (5500) ≠ 0 ∧
  (5) ≠ 0 ∧
  (25) ≠ 0 ∧
  (44000) ≠ 0 ∧
  0 ≤ w_185_0

abbrev parallel_parallel_generatedRoot_100_195.constraints_12 (backend : MxxRuntime.BackendContext) (hashModel : MxxRuntime.HashModel) (params : Params) (i_0 : Nat) (i_1 : Nat) (w_5_0 : ByteArray) (w_169_0 : Fin 176000 → Int) (w_172_0 : Int) (w_173_0 : Int) (w_174_0 : Fin 50 → mxxMat2) (w_174_1 : Fin 50 → mxxMat2) (w_175_0 : mxxMat2) (w_176_0 : mxxMat2) (w_177_0 : mxxMat2) (w_178_0 : mxxMat2) (w_179_0 : mxxMat2) (w_180_0 : mxxMat2) (w_181_0 : mxxMat2) (w_181_1 : mxxMat2) : Prop :=
  (5) ≠ 0 ∧
  (25) ≠ 0 ∧
  (5500) ≠ 0 ∧
  (5) ≠ 0 ∧
  (5500) ≠ 0 ∧
  (5) ≠ 0 ∧
  (25) ≠ 0 ∧
  (44000) ≠ 0 ∧
  (5500) ≠ 0 ∧
  (5500) ≠ 0 ∧
  (5) ≠ 0 ∧
  (25) ≠ 0 ∧
  (5500) ≠ 0 ∧
  (5) ≠ 0 ∧
  (5500) ≠ 0 ∧
  (5) ≠ 0 ∧
  (25) ≠ 0 ∧
  (44000) ≠ 0 ∧
  0 ≤ w_172_0 ∧
  w_172_0 < 176000 ∧
  MxxRuntime.familyGetDynamic w_169_0 w_172_0 w_173_0 ∧
  (50) = 50 ∧
  (∀ i : Fin 50, scope_633 backend hashModel params i_0 i_1 i (w_5_0, (w_173_0, ())) ((w_174_0 i), ((w_174_1 i), ()))) ∧
  MxxRuntime.familyGetStatic w_174_0 (0) w_175_0 ∧
  MxxRuntime.familyGetStatic w_174_0 (1) w_176_0 ∧
  MxxRuntime.familyGetStatic w_174_1 (0) w_178_0 ∧
  MxxRuntime.familyGetStatic w_174_1 (1) w_179_0 ∧
  0 ≤ (48) ∧
  MxxIR.IterRuns (fun (i : Nat) (current next : mxxMat2 × mxxMat2 × Unit) => scope_1292 backend hashModel params i_0 i_1 i (current.1, (current.2.1, (w_174_0, (w_174_1, ())))) next) (Int.toNat (48)) (w_177_0, (w_180_0, ())) (w_181_0, (w_181_1, ())) ∧
  0 ≤ 0 ∧
  0 < 1 ∧
  1 ≤ 1

abbrev parallel_parallel_generatedRoot_100_195.constraints_11 (backend : MxxRuntime.BackendContext) (i_1 : Nat) (w_164_0 : Fin 176000 → Int) (w_154_0 : mxxMat1) (w_155_0 : mxxMat11) (w_156_0 : mxxMat11) (w_158_0 : mxxMat3) (w_159_0 : mxxMat4) (w_160_0 : mxxMat4) (w_167_0 : Int) (w_168_0 : Int) : Prop :=
  MxxRuntime.gadgetDecomposeRuns backend 4096 25 w_154_0 w_155_0 ∧
  MxxRuntime.compactCenteredRebaseRuns 2048 w_155_0 w_156_0 ∧
  (5) ≠ 0 ∧
  0 ≤ ((Int.fmod ((Int.ofNat i_1)) (5))) ∧
  ((Int.fmod ((Int.ofNat i_1)) (5))) < 5 ∧
  MxxRuntime.gadgetDecomposeRuns backend 4096 25 w_158_0 w_159_0 ∧
  MxxRuntime.compactCenteredRebaseRuns 2048 w_159_0 w_160_0 ∧
  (5500) ≠ 0 ∧
  (5500) ≠ 0 ∧
  (5) ≠ 0 ∧
  (25) ≠ 0 ∧
  (5500) ≠ 0 ∧
  (5) ≠ 0 ∧
  (5500) ≠ 0 ∧
  (5) ≠ 0 ∧
  (25) ≠ 0 ∧
  (44000) ≠ 0 ∧
  (5500) ≠ 0 ∧
  (5500) ≠ 0 ∧
  (5) ≠ 0 ∧
  (25) ≠ 0 ∧
  (5500) ≠ 0 ∧
  (5) ≠ 0 ∧
  (5500) ≠ 0 ∧
  (5) ≠ 0 ∧
  (25) ≠ 0 ∧
  (44000) ≠ 0 ∧
  0 ≤ w_167_0 ∧
  w_167_0 < 176000 ∧
  MxxRuntime.familyGetDynamic w_164_0 w_167_0 w_168_0 ∧
  (5500) ≠ 0 ∧
  (5500) ≠ 0

abbrev parallel_parallel_generatedRoot_100_195.constraints_10 (backend : MxxRuntime.BackendContext) (hashModel : MxxRuntime.HashModel) (params : Params) (i_0 : Nat) (i_1 : Nat) (w_5_0 : ByteArray) (w_63_0 : Fin 35200 → Int) (w_64_0 : Int) (w_68_0 : Fin 35200 → Int) (w_69_0 : Int) (w_82_0 : ByteArray) (w_84_0 : Fin 17600 → mxxMat1) (w_87_0 : Fin 17600 → mxxMat1) (w_114_0 : Fin 17600 → mxxMat1) (w_117_0 : Fin 17600 → mxxMat1) (w_134_0 : Fin 8 → mxxMat1) (w_135_0 : Fin 8 → mxxMat1) (w_136_0 : Fin 8 → mxxMat1) (w_137_0 : Fin 8 → mxxMat1) (w_139_0 : Fin 8 → mxxMat1) (w_140_0 : Fin 8 → mxxMat1) (w_141_0 : Fin 8 → mxxMat1) (w_142_0 : Fin 8 → mxxMat1) (w_145_0 : mxxMat1) (w_147_0 : mxxMat1) (w_149_0 : mxxMat1) (w_151_0 : mxxMat1) (w_152_0 : mxxMat1) (w_152_1 : mxxMat1) (w_152_2 : mxxMat1) (w_152_3 : mxxMat1) (w_153_0 : mxxMat1) (w_154_0 : mxxMat1) : Prop :=
  (5) ≠ 0 ∧
  (25) ≠ 0 ∧
  (8) ≠ 0 ∧
  (1100) ≠ 0 ∧
  (1100) ≠ 0 ∧
  (5) ≠ 0 ∧
  (25) ≠ 0 ∧
  (1100) ≠ 0 ∧
  (5) ≠ 0 ∧
  (25) ≠ 0 ∧
  (8) ≠ 0 ∧
  (1100) ≠ 0 ∧
  (1100) ≠ 0 ∧
  (5) ≠ 0 ∧
  (25) ≠ 0 ∧
  (1100) ≠ 0 ∧
  (5) ≠ 0 ∧
  (25) ≠ 0 ∧
  (8) ≠ 0 ∧
  (1100) ≠ 0 ∧
  (1100) ≠ 0 ∧
  (5) ≠ 0 ∧
  (25) ≠ 0 ∧
  (1100) ≠ 0 ∧
  (5) ≠ 0 ∧
  (25) ≠ 0 ∧
  (8) ≠ 0 ∧
  (1100) ≠ 0 ∧
  0 ≤ ((-1 + (Int.fdiv (8800) (1100)))) ∧
  MxxIR.IterRuns (fun (i : Nat) (current next : mxxMat1 × mxxMat1 × mxxMat1 × mxxMat1 × Unit) => scope_1291 backend hashModel params i_0 i_1 i (current.1, (current.2.1, (current.2.2.1, (current.2.2.2.1, (w_5_0, (w_63_0, (w_64_0, (w_68_0, (w_69_0, (w_82_0, (w_84_0, (w_87_0, (w_114_0, (w_117_0, (w_134_0, (w_135_0, (w_136_0, (w_137_0, (w_139_0, (w_140_0, (w_141_0, (w_142_0, ())))))))))))))))))))))) next) (Int.toNat ((-1 + (Int.fdiv (8800) (1100))))) (w_145_0, (w_147_0, (w_149_0, (w_151_0, ())))) (w_152_0, (w_152_1, (w_152_2, (w_152_3, ())))) ∧
  MxxRuntime.gadgetMatrixRuns backend 4096 25 w_153_0 ∧
  MxxRuntime.centeredRebaseRuns w_153_0 w_154_0

abbrev parallel_parallel_generatedRoot_100_195.constraints_9 (backend : MxxRuntime.BackendContext) (hashModel : MxxRuntime.HashModel) (params : Params) (i_0 : Nat) (i_1 : Nat) (w_5_0 : ByteArray) (w_63_0 : Fin 35200 → Int) (w_64_0 : Int) (w_82_0 : ByteArray) (w_114_0 : Fin 17600 → mxxMat1) (w_117_0 : Fin 17600 → mxxMat1) (w_134_0 : Fin 8 → mxxMat1) (w_135_0 : Fin 8 → mxxMat1) (w_136_0 : Fin 8 → mxxMat1) (w_137_0 : Fin 8 → mxxMat1) (w_139_0 : Fin 8 → mxxMat1) (w_140_0 : Fin 8 → mxxMat1) (w_141_0 : Fin 8 → mxxMat1) (w_142_0 : Fin 8 → mxxMat1) (w_61_0 : mxxMat1) (w_62_0 : mxxMat1) (w_103_0 : mxxMat1) (w_103_1 : mxxMat1) (w_103_2 : mxxMat1) (w_103_3 : mxxMat1) (w_128_0 : mxxMat2) (w_128_1 : mxxMat2) (w_129_0 : mxxMat1) (w_130_0 : mxxMat1) (w_131_0 : mxxMat1) (w_132_0 : mxxMat1) (w_133_0 : mxxMat1) (w_133_1 : mxxMat1) (w_133_2 : mxxMat1) (w_133_3 : mxxMat1) (w_138_0 : mxxMat1) (w_138_1 : mxxMat1) (w_138_2 : mxxMat1) (w_138_3 : mxxMat1) (w_143_0 : mxxMat1) (w_143_1 : mxxMat1) (w_143_2 : mxxMat1) (w_143_3 : mxxMat1) : Prop :=
  0 ≤ 0 ∧
  0 < 1 ∧
  1 ≤ 1 ∧
  0 ≤ 25 ∧
  25 < 50 ∧
  50 ≤ 50 ∧
  MxxRuntime.sliceMatrix w_128_0 0 1 25 50 w_130_0 ∧
  0 ≤ 0 ∧
  0 < 1 ∧
  1 ≤ 1 ∧
  0 ≤ 0 ∧
  0 < 25 ∧
  25 ≤ 50 ∧
  MxxRuntime.sliceMatrix w_128_1 0 1 0 25 w_131_0 ∧
  0 ≤ 0 ∧
  0 < 1 ∧
  1 ≤ 1 ∧
  0 ≤ 25 ∧
  25 < 50 ∧
  50 ≤ 50 ∧
  MxxRuntime.sliceMatrix w_128_1 0 1 25 50 w_132_0 ∧
  0 ≤ (1) ∧
  MxxIR.IterRuns (fun (i : Nat) (current next : mxxMat1 × mxxMat1 × mxxMat1 × mxxMat1 × Unit) => scope_1288 backend hashModel params i_0 i_1 i (current.1, (current.2.1, (current.2.2.1, (current.2.2.2.1, (w_5_0, (w_63_0, (w_64_0, (w_103_0, (w_103_1, (w_103_2, (w_103_3, (w_82_0, (w_114_0, (w_117_0, ())))))))))))))) next) (Int.toNat (1)) (w_129_0, (w_130_0, (w_131_0, (w_132_0, ())))) (w_133_0, (w_133_1, (w_133_2, (w_133_3, ())))) ∧
  0 ≤ (8) ∧
  MxxIR.IterRuns (fun (i : Nat) (current next : mxxMat1 × mxxMat1 × mxxMat1 × mxxMat1 × Unit) => scope_1289 backend hashModel params i_0 i_1 i (current.1, (current.2.1, (current.2.2.1, (current.2.2.2.1, (w_5_0, (w_133_0, (w_134_0, (w_135_0, (w_133_1, (w_136_0, (w_137_0, (w_133_2, (w_133_3, ()))))))))))))) next) (Int.toNat (8)) (w_62_0, (w_62_0, (w_62_0, (w_62_0, ())))) (w_138_0, (w_138_1, (w_138_2, (w_138_3, ())))) ∧
  0 ≤ (8) ∧
  MxxIR.IterRuns (fun (i : Nat) (current next : mxxMat1 × mxxMat1 × mxxMat1 × mxxMat1 × Unit) => scope_1290 backend hashModel params i_0 i_1 i (current.1, (current.2.1, (current.2.2.1, (current.2.2.2.1, (w_5_0, (w_138_0, (w_139_0, (w_140_0, (w_138_1, (w_141_0, (w_142_0, (w_138_2, (w_138_3, ()))))))))))))) next) (Int.toNat (8)) (w_61_0, (w_61_0, (w_61_0, (w_61_0, ())))) (w_143_0, (w_143_1, (w_143_2, (w_143_3, ())))) ∧
  (1100) ≠ 0 ∧
  (1100) ≠ 0 ∧
  (5) ≠ 0 ∧
  (25) ≠ 0 ∧
  (1100) ≠ 0

abbrev parallel_parallel_generatedRoot_100_195.constraints_8 (backend : MxxRuntime.BackendContext) (hashModel : MxxRuntime.HashModel) (params : Params) (i_0 : Nat) (i_1 : Nat) (w_82_0 : ByteArray) (w_117_0 : Fin 17600 → mxxMat1) (w_111_1 : mxxMat2) (w_112_0 : mxxMat1) (w_113_0 : mxxMat1) (w_115_0 : Int) (w_116_0 : mxxMat1) (w_118_0 : mxxMat1) (w_119_0 : mxxMat1) (w_120_0 : mxxMat1) (w_121_0 : Fin 50 → mxxMat2) (w_121_1 : Fin 50 → mxxMat2) (w_122_0 : mxxMat2) (w_123_0 : mxxMat2) (w_124_0 : mxxMat2) (w_125_0 : mxxMat2) (w_126_0 : mxxMat2) (w_127_0 : mxxMat2) (w_128_0 : mxxMat2) (w_128_1 : mxxMat2) (w_129_0 : mxxMat1) : Prop :=
  0 ≤ w_115_0 ∧
  w_115_0 < 17600 ∧
  MxxRuntime.familyGetDynamic w_117_0 w_115_0 w_118_0 ∧
  0 ≤ 0 ∧
  0 < 1 ∧
  1 ≤ 1 ∧
  0 ≤ 0 ∧
  0 < 25 ∧
  25 ≤ 50 ∧
  MxxRuntime.sliceMatrix w_111_1 0 1 0 25 w_119_0 ∧
  0 ≤ 0 ∧
  0 < 1 ∧
  1 ≤ 1 ∧
  0 ≤ 25 ∧
  25 < 50 ∧
  50 ≤ 50 ∧
  MxxRuntime.sliceMatrix w_111_1 0 1 25 50 w_120_0 ∧
  (50) = 50 ∧
  (∀ i : Fin 50, scope_632 backend hashModel params i_0 i_1 i (w_112_0, (w_82_0, (w_113_0, (w_116_0, (w_118_0, (w_119_0, (w_120_0, ()))))))) ((w_121_0 i), ((w_121_1 i), ()))) ∧
  MxxRuntime.familyGetStatic w_121_0 (0) w_122_0 ∧
  MxxRuntime.familyGetStatic w_121_0 (1) w_123_0 ∧
  MxxRuntime.familyGetStatic w_121_1 (0) w_125_0 ∧
  MxxRuntime.familyGetStatic w_121_1 (1) w_126_0 ∧
  0 ≤ (48) ∧
  MxxIR.IterRuns (fun (i : Nat) (current next : mxxMat2 × mxxMat2 × Unit) => scope_1287 backend hashModel params i_0 i_1 i (current.1, (current.2.1, (w_121_0, (w_121_1, ())))) next) (Int.toNat (48)) (w_124_0, (w_127_0, ())) (w_128_0, (w_128_1, ())) ∧
  0 ≤ 0 ∧
  0 < 1 ∧
  1 ≤ 1 ∧
  0 ≤ 0 ∧
  0 < 25 ∧
  25 ≤ 50 ∧
  MxxRuntime.sliceMatrix w_128_0 0 1 0 25 w_129_0

abbrev parallel_parallel_generatedRoot_100_195.constraints_7 (w_114_0 : Fin 17600 → mxxMat1) (w_111_0 : mxxMat2) (w_112_0 : mxxMat1) (w_113_0 : mxxMat1) (w_115_0 : Int) (w_116_0 : mxxMat1) : Prop :=
  0 < 1 ∧
  1 ≤ 1 ∧
  0 ≤ 0 ∧
  0 < 25 ∧
  25 ≤ 50 ∧
  MxxRuntime.sliceMatrix w_111_0 0 1 0 25 w_112_0 ∧
  0 ≤ 0 ∧
  0 < 1 ∧
  1 ≤ 1 ∧
  0 ≤ 25 ∧
  25 < 50 ∧
  50 ≤ 50 ∧
  MxxRuntime.sliceMatrix w_111_0 0 1 25 50 w_113_0 ∧
  (1100) ≠ 0 ∧
  (1100) ≠ 0 ∧
  (5) ≠ 0 ∧
  (25) ≠ 0 ∧
  (1100) ≠ 0 ∧
  (5) ≠ 0 ∧
  (25) ≠ 0 ∧
  (8800) ≠ 0 ∧
  (1100) ≠ 0 ∧
  (1100) ≠ 0 ∧
  (5) ≠ 0 ∧
  (25) ≠ 0 ∧
  (1100) ≠ 0 ∧
  (5) ≠ 0 ∧
  (25) ≠ 0 ∧
  (8800) ≠ 0 ∧
  0 ≤ w_115_0 ∧
  w_115_0 < 17600 ∧
  MxxRuntime.familyGetDynamic w_114_0 w_115_0 w_116_0

abbrev parallel_parallel_generatedRoot_100_195.constraints_6 (backend : MxxRuntime.BackendContext) (hashModel : MxxRuntime.HashModel) (params : Params) (i_0 : Nat) (i_1 : Nat) (w_5_0 : ByteArray) (w_68_0 : Fin 35200 → Int) (w_69_0 : Int) (w_82_0 : ByteArray) (w_84_0 : Fin 17600 → mxxMat1) (w_87_0 : Fin 17600 → mxxMat1) (w_67_0 : Int) (w_98_0 : mxxMat2) (w_98_1 : mxxMat2) (w_99_0 : mxxMat1) (w_100_0 : mxxMat1) (w_101_0 : mxxMat1) (w_102_0 : mxxMat1) (w_103_0 : mxxMat1) (w_103_1 : mxxMat1) (w_103_2 : mxxMat1) (w_103_3 : mxxMat1) (w_104_0 : Fin 50 → mxxMat2) (w_104_1 : Fin 50 → mxxMat2) (w_105_0 : mxxMat2) (w_106_0 : mxxMat2) (w_107_0 : mxxMat2) (w_108_0 : mxxMat2) (w_109_0 : mxxMat2) (w_110_0 : mxxMat2) (w_111_0 : mxxMat2) (w_111_1 : mxxMat2) : Prop :=
  0 ≤ 0 ∧
  0 < 1 ∧
  1 ≤ 1 ∧
  0 ≤ 25 ∧
  25 < 50 ∧
  50 ≤ 50 ∧
  MxxRuntime.sliceMatrix w_98_0 0 1 25 50 w_100_0 ∧
  0 ≤ 0 ∧
  0 < 1 ∧
  1 ≤ 1 ∧
  0 ≤ 0 ∧
  0 < 25 ∧
  25 ≤ 50 ∧
  MxxRuntime.sliceMatrix w_98_1 0 1 0 25 w_101_0 ∧
  0 ≤ 0 ∧
  0 < 1 ∧
  1 ≤ 1 ∧
  0 ≤ 25 ∧
  25 < 50 ∧
  50 ≤ 50 ∧
  MxxRuntime.sliceMatrix w_98_1 0 1 25 50 w_102_0 ∧
  0 ≤ (1) ∧
  MxxIR.IterRuns (fun (i : Nat) (current next : mxxMat1 × mxxMat1 × mxxMat1 × mxxMat1 × Unit) => scope_1285 backend hashModel params i_0 i_1 i (current.1, (current.2.1, (current.2.2.1, (current.2.2.2.1, (w_5_0, (w_68_0, (w_69_0, (w_82_0, (w_84_0, (w_87_0, ())))))))))) next) (Int.toNat (1)) (w_99_0, (w_100_0, (w_101_0, (w_102_0, ())))) (w_103_0, (w_103_1, (w_103_2, (w_103_3, ())))) ∧
  (50) = 50 ∧
  (∀ i : Fin 50, scope_631 backend hashModel params i_0 i_1 i (w_5_0, (w_67_0, (w_103_0, (w_103_1, (w_103_2, (w_103_3, ())))))) ((w_104_0 i), ((w_104_1 i), ()))) ∧
  MxxRuntime.familyGetStatic w_104_0 (0) w_105_0 ∧
  MxxRuntime.familyGetStatic w_104_0 (1) w_106_0 ∧
  MxxRuntime.familyGetStatic w_104_1 (0) w_108_0 ∧
  MxxRuntime.familyGetStatic w_104_1 (1) w_109_0 ∧
  0 ≤ (48) ∧
  MxxIR.IterRuns (fun (i : Nat) (current next : mxxMat2 × mxxMat2 × Unit) => scope_1286 backend hashModel params i_0 i_1 i (current.1, (current.2.1, (w_104_0, (w_104_1, ())))) next) (Int.toNat (48)) (w_107_0, (w_110_0, ())) (w_111_0, (w_111_1, ())) ∧
  0 ≤ 0

abbrev parallel_parallel_generatedRoot_100_195.constraints_5 (backend : MxxRuntime.BackendContext) (hashModel : MxxRuntime.HashModel) (params : Params) (i_0 : Nat) (i_1 : Nat) (w_82_0 : ByteArray) (w_87_0 : Fin 17600 → mxxMat1) (w_80_1 : mxxMat2) (w_81_0 : mxxMat1) (w_83_0 : mxxMat1) (w_85_0 : Int) (w_86_0 : mxxMat1) (w_88_0 : mxxMat1) (w_89_0 : mxxMat1) (w_90_0 : mxxMat1) (w_91_0 : Fin 50 → mxxMat2) (w_91_1 : Fin 50 → mxxMat2) (w_92_0 : mxxMat2) (w_93_0 : mxxMat2) (w_94_0 : mxxMat2) (w_95_0 : mxxMat2) (w_96_0 : mxxMat2) (w_97_0 : mxxMat2) (w_98_0 : mxxMat2) (w_98_1 : mxxMat2) (w_99_0 : mxxMat1) : Prop :=
  0 ≤ w_85_0 ∧
  w_85_0 < 17600 ∧
  MxxRuntime.familyGetDynamic w_87_0 w_85_0 w_88_0 ∧
  0 ≤ 0 ∧
  0 < 1 ∧
  1 ≤ 1 ∧
  0 ≤ 0 ∧
  0 < 25 ∧
  25 ≤ 50 ∧
  MxxRuntime.sliceMatrix w_80_1 0 1 0 25 w_89_0 ∧
  0 ≤ 0 ∧
  0 < 1 ∧
  1 ≤ 1 ∧
  0 ≤ 25 ∧
  25 < 50 ∧
  50 ≤ 50 ∧
  MxxRuntime.sliceMatrix w_80_1 0 1 25 50 w_90_0 ∧
  (50) = 50 ∧
  (∀ i : Fin 50, scope_630 backend hashModel params i_0 i_1 i (w_81_0, (w_82_0, (w_83_0, (w_86_0, (w_88_0, (w_89_0, (w_90_0, ()))))))) ((w_91_0 i), ((w_91_1 i), ()))) ∧
  MxxRuntime.familyGetStatic w_91_0 (0) w_92_0 ∧
  MxxRuntime.familyGetStatic w_91_0 (1) w_93_0 ∧
  MxxRuntime.familyGetStatic w_91_1 (0) w_95_0 ∧
  MxxRuntime.familyGetStatic w_91_1 (1) w_96_0 ∧
  0 ≤ (48) ∧
  MxxIR.IterRuns (fun (i : Nat) (current next : mxxMat2 × mxxMat2 × Unit) => scope_1284 backend hashModel params i_0 i_1 i (current.1, (current.2.1, (w_91_0, (w_91_1, ())))) next) (Int.toNat (48)) (w_94_0, (w_97_0, ())) (w_98_0, (w_98_1, ())) ∧
  0 ≤ 0 ∧
  0 < 1 ∧
  1 ≤ 1 ∧
  0 ≤ 0 ∧
  0 < 25 ∧
  25 ≤ 50 ∧
  MxxRuntime.sliceMatrix w_98_0 0 1 0 25 w_99_0

abbrev parallel_parallel_generatedRoot_100_195.constraints_4 (w_84_0 : Fin 17600 → mxxMat1) (w_80_0 : mxxMat2) (w_81_0 : mxxMat1) (w_83_0 : mxxMat1) (w_85_0 : Int) (w_86_0 : mxxMat1) : Prop :=
  0 < 1 ∧
  1 ≤ 1 ∧
  0 ≤ 0 ∧
  0 < 25 ∧
  25 ≤ 50 ∧
  MxxRuntime.sliceMatrix w_80_0 0 1 0 25 w_81_0 ∧
  0 ≤ 0 ∧
  0 < 1 ∧
  1 ≤ 1 ∧
  0 ≤ 25 ∧
  25 < 50 ∧
  50 ≤ 50 ∧
  MxxRuntime.sliceMatrix w_80_0 0 1 25 50 w_83_0 ∧
  (1100) ≠ 0 ∧
  (1100) ≠ 0 ∧
  (5) ≠ 0 ∧
  (25) ≠ 0 ∧
  (1100) ≠ 0 ∧
  (5) ≠ 0 ∧
  (25) ≠ 0 ∧
  (8800) ≠ 0 ∧
  (1100) ≠ 0 ∧
  (1100) ≠ 0 ∧
  (5) ≠ 0 ∧
  (25) ≠ 0 ∧
  (1100) ≠ 0 ∧
  (5) ≠ 0 ∧
  (25) ≠ 0 ∧
  (8800) ≠ 0 ∧
  0 ≤ w_85_0 ∧
  w_85_0 < 17600 ∧
  MxxRuntime.familyGetDynamic w_84_0 w_85_0 w_86_0

abbrev parallel_parallel_generatedRoot_100_195.constraints_3 (backend : MxxRuntime.BackendContext) (hashModel : MxxRuntime.HashModel) (params : Params) (i_0 : Nat) (i_1 : Nat) (w_5_0 : ByteArray) (w_63_0 : Fin 35200 → Int) (w_68_0 : Fin 35200 → Int) (w_66_0 : Int) (w_67_0 : Int) (w_71_0 : Int) (w_72_0 : Int) (w_73_0 : Fin 50 → mxxMat2) (w_73_1 : Fin 50 → mxxMat2) (w_74_0 : mxxMat2) (w_75_0 : mxxMat2) (w_76_0 : mxxMat2) (w_77_0 : mxxMat2) (w_78_0 : mxxMat2) (w_79_0 : mxxMat2) (w_80_0 : mxxMat2) (w_80_1 : mxxMat2) : Prop :=
  (8800) ≠ 0 ∧
  0 ≤ w_66_0 ∧
  w_66_0 < 35200 ∧
  MxxRuntime.familyGetDynamic w_63_0 w_66_0 w_67_0 ∧
  (1100) ≠ 0 ∧
  (1100) ≠ 0 ∧
  (5) ≠ 0 ∧
  (25) ≠ 0 ∧
  (1100) ≠ 0 ∧
  (5) ≠ 0 ∧
  (25) ≠ 0 ∧
  (8800) ≠ 0 ∧
  (1100) ≠ 0 ∧
  (1100) ≠ 0 ∧
  (5) ≠ 0 ∧
  (25) ≠ 0 ∧
  (1100) ≠ 0 ∧
  (5) ≠ 0 ∧
  (25) ≠ 0 ∧
  (8800) ≠ 0 ∧
  0 ≤ w_71_0 ∧
  w_71_0 < 35200 ∧
  MxxRuntime.familyGetDynamic w_68_0 w_71_0 w_72_0 ∧
  (50) = 50 ∧
  (∀ i : Fin 50, scope_629 backend hashModel params i_0 i_1 i (w_5_0, (w_72_0, ())) ((w_73_0 i), ((w_73_1 i), ()))) ∧
  MxxRuntime.familyGetStatic w_73_0 (0) w_74_0 ∧
  MxxRuntime.familyGetStatic w_73_0 (1) w_75_0 ∧
  MxxRuntime.familyGetStatic w_73_1 (0) w_77_0 ∧
  MxxRuntime.familyGetStatic w_73_1 (1) w_78_0 ∧
  0 ≤ (48) ∧
  MxxIR.IterRuns (fun (i : Nat) (current next : mxxMat2 × mxxMat2 × Unit) => scope_1283 backend hashModel params i_0 i_1 i (current.1, (current.2.1, (w_73_0, (w_73_1, ())))) next) (Int.toNat (48)) (w_76_0, (w_79_0, ())) (w_80_0, (w_80_1, ())) ∧
  0 ≤ 0

abbrev parallel_parallel_generatedRoot_100_195.constraints_2 (backend : MxxRuntime.BackendContext) (i_1 : Nat) (w_55_0 : mxxMat1) (w_56_0 : mxxMat3) (w_57_0 : mxxMat4) (w_58_0 : mxxMat4) : Prop :=
  ((Int.fmod ((Int.ofNat i_1)) (5))) < 5 ∧
  (5) ≠ 0 ∧
  0 ≤ ((Int.fmod ((Int.ofNat i_1)) (5))) ∧
  ((Int.fmod ((Int.ofNat i_1)) (5))) < 5 ∧
  0 ≤ 0 ∧
  0 < 1 ∧
  1 ≤ 1 ∧
  (5) ≠ 0 ∧
  (25) ≠ 0 ∧
  (5) ≠ 0 ∧
  (25) ≠ 0 ∧
  0 ≤ (Int.fmod ((Int.fdiv ((Int.ofNat i_1)) (5))) (25)) ∧
  (Int.fmod ((Int.fdiv ((Int.ofNat i_1)) (5))) (25)) < (1 + (Int.fmod ((Int.fdiv ((Int.ofNat i_1)) (5))) (25))) ∧
  (1 + (Int.fmod ((Int.fdiv ((Int.ofNat i_1)) (5))) (25))) ≤ 25 ∧
  MxxRuntime.sliceMatrix w_55_0 0 1 (Int.fmod ((Int.fdiv ((Int.ofNat i_1)) (5))) (25)) (1 + (Int.fmod ((Int.fdiv ((Int.ofNat i_1)) (5))) (25))) w_56_0 ∧
  MxxRuntime.gadgetDecomposeRuns backend 4096 25 w_56_0 w_57_0 ∧
  MxxRuntime.compactCenteredRebaseRuns 2048 w_57_0 w_58_0 ∧
  (1100) ≠ 0 ∧
  (1100) ≠ 0 ∧
  (5) ≠ 0 ∧
  (25) ≠ 0 ∧
  (1100) ≠ 0 ∧
  (5) ≠ 0 ∧
  (25) ≠ 0 ∧
  (8800) ≠ 0 ∧
  (1100) ≠ 0 ∧
  (1100) ≠ 0 ∧
  (5) ≠ 0 ∧
  (25) ≠ 0 ∧
  (1100) ≠ 0 ∧
  (5) ≠ 0 ∧
  (25) ≠ 0

abbrev parallel_parallel_generatedRoot_100_195.constraints_1 (backend : MxxRuntime.BackendContext) (hashModel : MxxRuntime.HashModel) (params : Params) (i_0 : Nat) (i_1 : Nat) (w_4_0 : mxxMat1) (w_5_0 : ByteArray) (w_40_0 : mxxMat1) (w_41_0 : Fin 7 → mxxMat1) (w_42_0 : Fin 7 → mxxMat1) (w_43_0 : Fin 7 → mxxMat1) (w_44_0 : Fin 7 → mxxMat1) (w_45_0 : mxxMat1) (w_46_0 : mxxMat1) (w_6_0 : mxxMat1) (w_18_0 : Int) (w_27_0 : mxxMat9) (w_28_0 : mxxMat8) (w_29_0 : mxxMat8) (w_30_0 : mxxMat8) (w_31_0 : mxxMat10) (w_32_0 : mxxMat10) (w_34_0 : Int) (w_38_0 : Int) (w_39_0 : mxxMat1) (w_47_0 : mxxMat1) (w_47_1 : mxxMat1) (w_47_2 : mxxMat1) (w_47_3 : mxxMat1) (w_48_0 : mxxMat1) (w_49_0 : mxxMat1) (w_50_0 : mxxMat1) (w_51_0 : mxxMat1) (w_52_0 : mxxMat1) (w_53_0 : mxxMat1) : Prop :=
  (5) ≠ 0 ∧
  (25) ≠ 0 ∧
  0 ≤ (Int.fmod ((Int.fdiv ((Int.ofNat i_1)) (5))) (25)) ∧
  (Int.fmod ((Int.fdiv ((Int.ofNat i_1)) (5))) (25)) < (1 + (Int.fmod ((Int.fdiv ((Int.ofNat i_1)) (5))) (25))) ∧
  (1 + (Int.fmod ((Int.fdiv ((Int.ofNat i_1)) (5))) (25))) ≤ 25 ∧
  MxxRuntime.sliceMatrix w_27_0 0 2 (Int.fmod ((Int.fdiv ((Int.ofNat i_1)) (5))) (25)) (1 + (Int.fmod ((Int.fdiv ((Int.ofNat i_1)) (5))) (25))) w_28_0 ∧
  MxxRuntime.modulusReduceRuns w_28_0 w_29_0 ∧
  (5) ≠ 0 ∧
  0 ≤ ((Int.fmod ((Int.ofNat i_1)) (5))) ∧
  ((Int.fmod ((Int.ofNat i_1)) (5))) < 5 ∧
  MxxRuntime.gadgetDecomposeRuns backend 4096 25 w_30_0 w_31_0 ∧
  MxxRuntime.compactCenteredRebaseRuns 2048 w_31_0 w_32_0 ∧
  w_34_0 ≠ 0 ∧
  0 ≤ (1) ∧
  MxxIR.IterRuns (fun (i : Nat) (current next : mxxMat1 × mxxMat1 × mxxMat1 × mxxMat1 × Unit) => scope_1282 backend hashModel params i_0 i_1 i (current.1, (current.2.1, (current.2.2.1, (current.2.2.2.1, (w_5_0, (w_40_0, (w_41_0, (w_42_0, (w_4_0, (w_43_0, (w_44_0, (w_45_0, (w_46_0, ()))))))))))))) next) (Int.toNat (1)) (w_39_0, (w_39_0, (w_39_0, (w_39_0, ())))) (w_47_0, (w_47_1, (w_47_2, (w_47_3, ())))) ∧
  0 ≤ w_38_0 ∧
  w_38_0 < 2 ∧
  2 = 2 ∧
  MxxRuntime.select w_38_0 [w_47_1, w_4_0] w_48_0 ∧
  0 ≤ w_38_0 ∧
  w_38_0 < 2 ∧
  2 = 2 ∧
  MxxRuntime.select w_38_0 [w_6_0, w_6_0] w_49_0 ∧
  0 ≤ w_18_0 ∧
  w_18_0 < 2 ∧
  2 = 2 ∧
  MxxRuntime.select w_18_0 [w_48_0, w_49_0] w_50_0 ∧
  MxxRuntime.gadgetMatrixRuns backend 4096 25 w_51_0 ∧
  MxxRuntime.centeredRebaseRuns w_51_0 w_52_0 ∧
  MxxRuntime.modulusReduceRuns w_52_0 w_53_0 ∧
  (5) ≠ 0 ∧
  0 ≤ ((Int.fmod ((Int.ofNat i_1)) (5)))

abbrev parallel_parallel_generatedRoot_100_195.constraints_0 (hashModel : MxxRuntime.HashModel) (i_0 : Nat) (i_1 : Nat) (w_0_0 : Fin 1 → mxxMat0) (w_2_0 : Fin 1 → MxxRuntime.TrapdoorValue (mxxMat0) Unit) (w_4_0 : mxxMat1) (w_5_0 : ByteArray) (w_19_0 : ByteArray) (w_1_0 : mxxMat0) (w_3_0 : MxxRuntime.TrapdoorValue (mxxMat0) Unit) (w_6_0 : mxxMat1) (w_7_0 : mxxMat2) (w_9_0 : Int) (w_11_0 : Int) (w_17_0 : Int) (w_18_0 : Int) (w_20_0 : Int) (w_21_0 : mxxMat1) (w_22_0 : mxxMat1) (w_23_0 : mxxMat9) (w_24_0 : mxxMat1) (w_25_0 : mxxMat1) (w_26_0 : mxxMat9) (w_27_0 : mxxMat9) : Prop :=
  MxxRuntime.familyGetStatic w_0_0 (0) w_1_0 ∧
  MxxRuntime.familyGetStatic w_2_0 (0) w_3_0 ∧
  (2) ≠ 0 ∧
  MxxRuntime.hashSample (hashModel) ([114, 110, 115, 45, 98, 103, 103, 47, 114, 111, 111, 116, 45, 105, 110, 112, 117, 116, 47, 100, 105, 111, 50, 47, 108, 97, 98, 101, 108, 45, 48]) ([.bytes [109, 101, 109, 98, 101, 114], .integer (1), .bytes [100, 111, 109, 97, 105, 110], .u64Le ((Int.fdiv ((Int.ofNat i_0)) (2))), .bytes [99, 111, 109, 112, 111, 110, 101, 110, 116], .u64Le (1)]) (w_5_0) w_6_0 ∧
  MxxRuntime.concatColumns w_4_0 w_6_0 w_7_0 ∧
  w_9_0 ≠ 0 ∧
  w_11_0 ≠ 0 ∧
  w_17_0 ≠ 0 ∧
  (5) ≠ 0 ∧
  (25) ≠ 0 ∧
  (2) ≠ 0 ∧
  0 ≤ ((Int.fdiv ((Int.fdiv ((Int.fdiv ((Int.ofNat i_1)) (5))) (25))) (2))) ∧
  ((Int.fdiv ((Int.fdiv ((Int.fdiv ((Int.ofNat i_1)) (5))) (25))) (2))) < 8 ∧
  (2) ≠ 0 ∧
  MxxRuntime.hashSample (hashModel) ([114, 110, 115, 45, 98, 103, 103, 47, 114, 111, 111, 116, 45, 108, 117, 116, 45, 97]) ([.integer w_20_0, .bytes [100, 111, 109, 97, 105, 110], .u64Le ((1 + (Int.fdiv ((Int.ofNat i_0)) (2)))), .bytes [99, 111, 109, 112, 111, 110, 101, 110, 116], .u64Le (0)]) (w_19_0) w_21_0 ∧
  (2) ≠ 0 ∧
  MxxRuntime.hashSample (hashModel) ([114, 110, 115, 45, 98, 103, 103, 47, 114, 111, 111, 116, 45, 108, 117, 116, 45, 97]) ([.integer w_20_0, .bytes [100, 111, 109, 97, 105, 110], .u64Le ((1 + (Int.fdiv ((Int.ofNat i_0)) (2)))), .bytes [99, 111, 109, 112, 111, 110, 101, 110, 116], .u64Le (2)]) (w_19_0) w_22_0 ∧
  MxxRuntime.concatRows w_21_0 w_22_0 w_23_0 ∧
  (2) ≠ 0 ∧
  MxxRuntime.hashSample (hashModel) ([114, 110, 115, 45, 98, 103, 103, 47, 114, 111, 111, 116, 45, 108, 117, 116, 45, 97]) ([.integer w_20_0, .bytes [100, 111, 109, 97, 105, 110], .u64Le ((1 + (Int.fdiv ((Int.ofNat i_0)) (2)))), .bytes [99, 111, 109, 112, 111, 110, 101, 110, 116], .u64Le (1)]) (w_19_0) w_24_0 ∧
  (2) ≠ 0 ∧
  MxxRuntime.hashSample (hashModel) ([114, 110, 115, 45, 98, 103, 103, 47, 114, 111, 111, 116, 45, 108, 117, 116, 45, 97]) ([.integer w_20_0, .bytes [100, 111, 109, 97, 105, 110], .u64Le ((1 + (Int.fdiv ((Int.ofNat i_0)) (2)))), .bytes [99, 111, 109, 112, 111, 110, 101, 110, 116], .u64Le (3)]) (w_19_0) w_25_0 ∧
  MxxRuntime.concatRows w_24_0 w_25_0 w_26_0 ∧
  0 ≤ w_18_0 ∧
  w_18_0 < 2 ∧
  2 = 2 ∧
  MxxRuntime.select w_18_0 [w_23_0, w_26_0] w_27_0 ∧
  0 ≤ 0 ∧
  0 < 2 ∧
  2 ≤ 2 ∧
  (5) ≠ 0 ∧
  (25) ≠ 0

abbrev parallel_parallel_generatedRoot_100_195.body (backend : MxxRuntime.BackendContext) (hashModel : MxxRuntime.HashModel) (params : Params) (i_0 : Nat) (i_1 : Nat) (inputs : (parallel_parallel_generatedRoot_100_195.InputType)) (outputs : mxxMat7) (witness : parallel_parallel_generatedRoot_100_195.Witness) : Prop :=
  let _params := params
  let _backend := backend
  let w_0_0 : Fin 1 → mxxMat0 := inputs.1
  let w_2_0 : Fin 1 → MxxRuntime.TrapdoorValue (mxxMat0) Unit := inputs.2.1
  let w_4_0 : mxxMat1 := inputs.2.2.1
  let w_5_0 : ByteArray := inputs.2.2.2.1
  let w_19_0 : ByteArray := inputs.2.2.2.2.1
  let w_40_0 : mxxMat1 := inputs.2.2.2.2.2.1
  let w_41_0 : Fin 7 → mxxMat1 := inputs.2.2.2.2.2.2.1
  let w_42_0 : Fin 7 → mxxMat1 := inputs.2.2.2.2.2.2.2.1
  let w_43_0 : Fin 7 → mxxMat1 := inputs.2.2.2.2.2.2.2.2.1
  let w_44_0 : Fin 7 → mxxMat1 := inputs.2.2.2.2.2.2.2.2.2.1
  let w_45_0 : mxxMat1 := inputs.2.2.2.2.2.2.2.2.2.2.1
  let w_46_0 : mxxMat1 := inputs.2.2.2.2.2.2.2.2.2.2.2.1
  let w_63_0 : Fin 35200 → Int := inputs.2.2.2.2.2.2.2.2.2.2.2.2.1
  let w_64_0 : Int := inputs.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  let w_68_0 : Fin 35200 → Int := inputs.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  let w_69_0 : Int := inputs.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  let w_82_0 : ByteArray := inputs.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  let w_84_0 : Fin 17600 → mxxMat1 := inputs.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  let w_87_0 : Fin 17600 → mxxMat1 := inputs.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  let w_114_0 : Fin 17600 → mxxMat1 := inputs.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  let w_117_0 : Fin 17600 → mxxMat1 := inputs.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  let w_134_0 : Fin 8 → mxxMat1 := inputs.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  let w_135_0 : Fin 8 → mxxMat1 := inputs.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  let w_136_0 : Fin 8 → mxxMat1 := inputs.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  let w_137_0 : Fin 8 → mxxMat1 := inputs.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  let w_139_0 : Fin 8 → mxxMat1 := inputs.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  let w_140_0 : Fin 8 → mxxMat1 := inputs.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  let w_141_0 : Fin 8 → mxxMat1 := inputs.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  let w_142_0 : Fin 8 → mxxMat1 := inputs.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  let w_164_0 : Fin 176000 → Int := inputs.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  let w_165_0 : Int := inputs.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  let w_169_0 : Fin 176000 → Int := inputs.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  let w_170_0 : Int := inputs.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  let w_184_0 : Fin 88000 → mxxMat1 := inputs.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  let w_187_0 : Fin 88000 → mxxMat1 := inputs.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  let w_214_0 : Fin 88000 → mxxMat1 := inputs.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  let w_217_0 : Fin 88000 → mxxMat1 := inputs.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  let w_234_0 : Fin 8 → mxxMat1 := inputs.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  let w_235_0 : Fin 8 → mxxMat1 := inputs.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  let w_236_0 : Fin 8 → mxxMat1 := inputs.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  let w_237_0 : Fin 8 → mxxMat1 := inputs.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  let w_1_0 := witness.w_1_0
  let w_3_0 := witness.w_3_0
  let w_6_0 := witness.w_6_0
  let w_7_0 := witness.w_7_0
  let w_8_0 : Int := (Int.ofNat i_1)
  let w_9_0 : Int := 5
  let w_10_0 : Int := (w_8_0 / w_9_0)
  let w_11_0 : Int := 25
  let w_12_0 : Int := (w_10_0 / w_11_0)
  let w_13_0 : Int := 24
  let w_14_0 : Int := (w_12_0 + w_13_0)
  let w_15_0 : Int := 24
  let w_16_0 : Int := (w_14_0 - w_15_0)
  let w_17_0 : Int := 2
  let w_18_0 : Int := (w_16_0 % w_17_0)
  let w_20_0 : Int := (MxxIR.selectInt ((Int.fdiv ((Int.fdiv ((Int.fdiv ((Int.ofNat i_1)) (5))) (25))) (2))) [(1), (3), (5), (7), (9), (11), (13), (15)])
  let w_21_0 := witness.w_21_0
  let w_22_0 := witness.w_22_0
  let w_23_0 := witness.w_23_0
  let w_24_0 := witness.w_24_0
  let w_25_0 := witness.w_25_0
  let w_26_0 := witness.w_26_0
  let w_27_0 := witness.w_27_0
  let w_28_0 := witness.w_28_0
  let w_29_0 := witness.w_29_0
  let w_30_0 : mxxMat8 := MxxRuntime.matrixScale ((MxxIR.selectInt ((Int.fmod ((Int.ofNat i_1)) (5))) [(1606938044254428791916078459060479968194539524630727034176641), (1606938044254565807694577896670997561277593686540426466090209), (1606938044254771331362327096896778694705812889646799470123121), (1606938044255228050623992174508164557277769211170177223088561), (1606938044255707605848740785410594412685698358681526360823809)])) w_29_0
  let w_31_0 := witness.w_31_0
  let w_32_0 := witness.w_32_0
  let w_33_0 : mxxMat3 := MxxRuntime.matrixMul w_7_0 w_32_0
  let w_34_0 : Int := 2
  let w_35_0 : Int := (w_16_0 / w_34_0)
  let w_36_0 : Int := 0
  let w_37_0 : Bool := decide (w_35_0 = w_36_0)
  let w_38_0 : Int := if w_37_0 then 1 else 0
  let w_39_0 : mxxMat1 := (0 : mxxMat1)
  let w_47_0 := witness.w_47_0
  let w_47_1 := witness.w_47_1
  let w_47_2 := witness.w_47_2
  let w_47_3 := witness.w_47_3
  let w_48_0 := witness.w_48_0
  let w_49_0 := witness.w_49_0
  let w_50_0 := witness.w_50_0
  let w_51_0 := witness.w_51_0
  let w_52_0 := witness.w_52_0
  let w_53_0 := witness.w_53_0
  let w_54_0 : mxxMat1 := MxxRuntime.matrixScale ((MxxIR.selectInt ((Int.fmod ((Int.ofNat i_1)) (5))) [(11560550400), (1125894775373377), (7254835200), (1125871968844913), (157994188800)])) w_53_0
  let w_55_0 : mxxMat1 := MxxRuntime.matrixScale ((MxxIR.selectInt ((Int.fmod ((Int.ofNat i_1)) (5))) [(mxxNat7), (mxxNat8), (mxxNat9), (mxxNat10), (mxxNat11)])) w_54_0
  let w_56_0 := witness.w_56_0
  let w_57_0 := witness.w_57_0
  let w_58_0 := witness.w_58_0
  let w_59_0 : mxxMat3 := MxxRuntime.matrixMul w_50_0 w_58_0
  let w_60_0 : mxxMat3 := MxxRuntime.matrixSub w_33_0 w_59_0
  let w_61_0 : mxxMat1 := (0 : mxxMat1)
  let w_62_0 : mxxMat1 := (0 : mxxMat1)
  let w_65_0 : Int := ((2 * (Int.fdiv ((((600 * (Int.fdiv (8800) (1100))) + ((25 * (Int.fdiv (8800) (1100))) * (Int.fdiv ((Int.fdiv ((Int.ofNat i_1)) (5))) (25)))) + ((Int.fdiv (8800) (1100)) * (Int.fmod ((Int.fdiv ((Int.ofNat i_1)) (5))) (25))))) (8800))) + (2 * (Int.fmod ((((600 * (Int.fdiv (8800) (1100))) + ((25 * (Int.fdiv (8800) (1100))) * (Int.fdiv ((Int.fdiv ((Int.ofNat i_1)) (5))) (25)))) + ((Int.fdiv (8800) (1100)) * (Int.fmod ((Int.fdiv ((Int.ofNat i_1)) (5))) (25))))) (8800))))
  let w_66_0 : Int := (w_64_0 + w_65_0)
  let w_67_0 := witness.w_67_0
  let w_70_0 : Int := ((2 * (Int.fdiv ((((600 * (Int.fdiv (8800) (1100))) + ((25 * (Int.fdiv (8800) (1100))) * (Int.fdiv ((Int.fdiv ((Int.ofNat i_1)) (5))) (25)))) + ((Int.fdiv (8800) (1100)) * (Int.fmod ((Int.fdiv ((Int.ofNat i_1)) (5))) (25))))) (8800))) + (2 * (Int.fmod ((((600 * (Int.fdiv (8800) (1100))) + ((25 * (Int.fdiv (8800) (1100))) * (Int.fdiv ((Int.fdiv ((Int.ofNat i_1)) (5))) (25)))) + ((Int.fdiv (8800) (1100)) * (Int.fmod ((Int.fdiv ((Int.ofNat i_1)) (5))) (25))))) (8800))))
  let w_71_0 : Int := (w_69_0 + w_70_0)
  let w_72_0 := witness.w_72_0
  let w_73_0 := witness.w_73_0
  let w_73_1 := witness.w_73_1
  let w_74_0 := witness.w_74_0
  let w_75_0 := witness.w_75_0
  let w_76_0 : mxxMat2 := MxxRuntime.matrixAdd w_74_0 w_75_0
  let w_77_0 := witness.w_77_0
  let w_78_0 := witness.w_78_0
  let w_79_0 : mxxMat2 := MxxRuntime.matrixAdd w_77_0 w_78_0
  let w_80_0 := witness.w_80_0
  let w_80_1 := witness.w_80_1
  let w_81_0 := witness.w_81_0
  let w_83_0 := witness.w_83_0
  let w_85_0 : Int := ((2 * (Int.fdiv ((((600 * (Int.fdiv (8800) (1100))) + ((25 * (Int.fdiv (8800) (1100))) * (Int.fdiv ((Int.fdiv ((Int.ofNat i_1)) (5))) (25)))) + ((Int.fdiv (8800) (1100)) * (Int.fmod ((Int.fdiv ((Int.ofNat i_1)) (5))) (25))))) (8800))) + (2 * (Int.fmod ((((600 * (Int.fdiv (8800) (1100))) + ((25 * (Int.fdiv (8800) (1100))) * (Int.fdiv ((Int.fdiv ((Int.ofNat i_1)) (5))) (25)))) + ((Int.fdiv (8800) (1100)) * (Int.fmod ((Int.fdiv ((Int.ofNat i_1)) (5))) (25))))) (8800))))
  let w_86_0 := witness.w_86_0
  let w_88_0 := witness.w_88_0
  let w_89_0 := witness.w_89_0
  let w_90_0 := witness.w_90_0
  let w_91_0 := witness.w_91_0
  let w_91_1 := witness.w_91_1
  let w_92_0 := witness.w_92_0
  let w_93_0 := witness.w_93_0
  let w_94_0 : mxxMat2 := MxxRuntime.matrixAdd w_92_0 w_93_0
  let w_95_0 := witness.w_95_0
  let w_96_0 := witness.w_96_0
  let w_97_0 : mxxMat2 := MxxRuntime.matrixAdd w_95_0 w_96_0
  let w_98_0 := witness.w_98_0
  let w_98_1 := witness.w_98_1
  let w_99_0 := witness.w_99_0
  let w_100_0 := witness.w_100_0
  let w_101_0 := witness.w_101_0
  let w_102_0 := witness.w_102_0
  let w_103_0 := witness.w_103_0
  let w_103_1 := witness.w_103_1
  let w_103_2 := witness.w_103_2
  let w_103_3 := witness.w_103_3
  let w_104_0 := witness.w_104_0
  let w_104_1 := witness.w_104_1
  let w_105_0 := witness.w_105_0
  let w_106_0 := witness.w_106_0
  let w_107_0 : mxxMat2 := MxxRuntime.matrixAdd w_105_0 w_106_0
  let w_108_0 := witness.w_108_0
  let w_109_0 := witness.w_109_0
  let w_110_0 : mxxMat2 := MxxRuntime.matrixAdd w_108_0 w_109_0
  let w_111_0 := witness.w_111_0
  let w_111_1 := witness.w_111_1
  let w_112_0 := witness.w_112_0
  let w_113_0 := witness.w_113_0
  let w_115_0 : Int := ((2 * (Int.fdiv ((((600 * (Int.fdiv (8800) (1100))) + ((25 * (Int.fdiv (8800) (1100))) * (Int.fdiv ((Int.fdiv ((Int.ofNat i_1)) (5))) (25)))) + ((Int.fdiv (8800) (1100)) * (Int.fmod ((Int.fdiv ((Int.ofNat i_1)) (5))) (25))))) (8800))) + (2 * (Int.fmod ((((600 * (Int.fdiv (8800) (1100))) + ((25 * (Int.fdiv (8800) (1100))) * (Int.fdiv ((Int.fdiv ((Int.ofNat i_1)) (5))) (25)))) + ((Int.fdiv (8800) (1100)) * (Int.fmod ((Int.fdiv ((Int.ofNat i_1)) (5))) (25))))) (8800))))
  let w_116_0 := witness.w_116_0
  let w_118_0 := witness.w_118_0
  let w_119_0 := witness.w_119_0
  let w_120_0 := witness.w_120_0
  let w_121_0 := witness.w_121_0
  let w_121_1 := witness.w_121_1
  let w_122_0 := witness.w_122_0
  let w_123_0 := witness.w_123_0
  let w_124_0 : mxxMat2 := MxxRuntime.matrixAdd w_122_0 w_123_0
  let w_125_0 := witness.w_125_0
  let w_126_0 := witness.w_126_0
  let w_127_0 : mxxMat2 := MxxRuntime.matrixAdd w_125_0 w_126_0
  let w_128_0 := witness.w_128_0
  let w_128_1 := witness.w_128_1
  let w_129_0 := witness.w_129_0
  let w_130_0 := witness.w_130_0
  let w_131_0 := witness.w_131_0
  let w_132_0 := witness.w_132_0
  let w_133_0 := witness.w_133_0
  let w_133_1 := witness.w_133_1
  let w_133_2 := witness.w_133_2
  let w_133_3 := witness.w_133_3
  let w_138_0 := witness.w_138_0
  let w_138_1 := witness.w_138_1
  let w_138_2 := witness.w_138_2
  let w_138_3 := witness.w_138_3
  let w_143_0 := witness.w_143_0
  let w_143_1 := witness.w_143_1
  let w_143_2 := witness.w_143_2
  let w_143_3 := witness.w_143_3
  let w_144_0 : Int := (Int.fmod ((((600 * (Int.fdiv (8800) (1100))) + ((25 * (Int.fdiv (8800) (1100))) * (Int.fdiv ((Int.fdiv ((Int.ofNat i_1)) (5))) (25)))) + ((Int.fdiv (8800) (1100)) * (Int.fmod ((Int.fdiv ((Int.ofNat i_1)) (5))) (25))))) (8))
  let w_145_0 : mxxMat1 := MxxRuntime.multiplyMonomial w_143_0 w_144_0
  let w_146_0 : Int := (Int.fmod ((((600 * (Int.fdiv (8800) (1100))) + ((25 * (Int.fdiv (8800) (1100))) * (Int.fdiv ((Int.fdiv ((Int.ofNat i_1)) (5))) (25)))) + ((Int.fdiv (8800) (1100)) * (Int.fmod ((Int.fdiv ((Int.ofNat i_1)) (5))) (25))))) (8))
  let w_147_0 : mxxMat1 := MxxRuntime.multiplyMonomial w_143_1 w_146_0
  let w_148_0 : Int := (Int.fmod ((((600 * (Int.fdiv (8800) (1100))) + ((25 * (Int.fdiv (8800) (1100))) * (Int.fdiv ((Int.fdiv ((Int.ofNat i_1)) (5))) (25)))) + ((Int.fdiv (8800) (1100)) * (Int.fmod ((Int.fdiv ((Int.ofNat i_1)) (5))) (25))))) (8))
  let w_149_0 : mxxMat1 := MxxRuntime.multiplyMonomial w_143_2 w_148_0
  let w_150_0 : Int := (Int.fmod ((((600 * (Int.fdiv (8800) (1100))) + ((25 * (Int.fdiv (8800) (1100))) * (Int.fdiv ((Int.fdiv ((Int.ofNat i_1)) (5))) (25)))) + ((Int.fdiv (8800) (1100)) * (Int.fmod ((Int.fdiv ((Int.ofNat i_1)) (5))) (25))))) (8))
  let w_151_0 : mxxMat1 := MxxRuntime.multiplyMonomial w_143_3 w_150_0
  let w_152_0 := witness.w_152_0
  let w_152_1 := witness.w_152_1
  let w_152_2 := witness.w_152_2
  let w_152_3 := witness.w_152_3
  let w_153_0 := witness.w_153_0
  let w_154_0 := witness.w_154_0
  let w_155_0 := witness.w_155_0
  let w_156_0 := witness.w_156_0
  let w_157_0 : mxxMat1 := MxxRuntime.matrixMul w_152_1 w_156_0
  let w_158_0 : mxxMat3 := (MxxRuntime.matrixPolynomial [((MxxIR.selectInt ((Int.fmod ((Int.ofNat i_1)) (5))) [(1606938044254428791916078459060479968194539524630727034176641), (1606938044254565807694577896670997561277593686540426466090209), (1606938044254771331362327096896778694705812889646799470123121), (1606938044255228050623992174508164557277769211170177223088561), (1606938044255707605848740785410594412685698358681526360823809)]))] : mxxMat3)
  let w_159_0 := witness.w_159_0
  let w_160_0 := witness.w_160_0
  let w_161_0 : mxxMat3 := MxxRuntime.matrixMul w_157_0 w_160_0
  let w_162_0 : mxxMat3 := MxxRuntime.matrixAdd w_60_0 w_161_0
  let w_163_0 : mxxMat1 := (0 : mxxMat1)
  let w_166_0 : Int := ((2 * (Int.fdiv (((((3000 * (Int.fdiv (44000) (5500))) + ((125 * (Int.fdiv (44000) (5500))) * (Int.fdiv ((Int.fdiv ((Int.ofNat i_1)) (5))) (25)))) + ((25 * (Int.fdiv (44000) (5500))) * (Int.fmod ((Int.ofNat i_1)) (5)))) + ((Int.fdiv (44000) (5500)) * (Int.fmod ((Int.fdiv ((Int.ofNat i_1)) (5))) (25))))) (44000))) + (2 * (Int.fmod (((((3000 * (Int.fdiv (44000) (5500))) + ((125 * (Int.fdiv (44000) (5500))) * (Int.fdiv ((Int.fdiv ((Int.ofNat i_1)) (5))) (25)))) + ((25 * (Int.fdiv (44000) (5500))) * (Int.fmod ((Int.ofNat i_1)) (5)))) + ((Int.fdiv (44000) (5500)) * (Int.fmod ((Int.fdiv ((Int.ofNat i_1)) (5))) (25))))) (44000))))
  let w_167_0 : Int := (w_165_0 + w_166_0)
  let w_168_0 := witness.w_168_0
  let w_171_0 : Int := ((2 * (Int.fdiv (((((3000 * (Int.fdiv (44000) (5500))) + ((125 * (Int.fdiv (44000) (5500))) * (Int.fdiv ((Int.fdiv ((Int.ofNat i_1)) (5))) (25)))) + ((25 * (Int.fdiv (44000) (5500))) * (Int.fmod ((Int.ofNat i_1)) (5)))) + ((Int.fdiv (44000) (5500)) * (Int.fmod ((Int.fdiv ((Int.ofNat i_1)) (5))) (25))))) (44000))) + (2 * (Int.fmod (((((3000 * (Int.fdiv (44000) (5500))) + ((125 * (Int.fdiv (44000) (5500))) * (Int.fdiv ((Int.fdiv ((Int.ofNat i_1)) (5))) (25)))) + ((25 * (Int.fdiv (44000) (5500))) * (Int.fmod ((Int.ofNat i_1)) (5)))) + ((Int.fdiv (44000) (5500)) * (Int.fmod ((Int.fdiv ((Int.ofNat i_1)) (5))) (25))))) (44000))))
  let w_172_0 : Int := (w_170_0 + w_171_0)
  let w_173_0 := witness.w_173_0
  let w_174_0 := witness.w_174_0
  let w_174_1 := witness.w_174_1
  let w_175_0 := witness.w_175_0
  let w_176_0 := witness.w_176_0
  let w_177_0 : mxxMat2 := MxxRuntime.matrixAdd w_175_0 w_176_0
  let w_178_0 := witness.w_178_0
  let w_179_0 := witness.w_179_0
  let w_180_0 : mxxMat2 := MxxRuntime.matrixAdd w_178_0 w_179_0
  let w_181_0 := witness.w_181_0
  let w_181_1 := witness.w_181_1
  let w_182_0 := witness.w_182_0
  let w_183_0 := witness.w_183_0
  let w_185_0 : Int := ((2 * (Int.fdiv (((((3000 * (Int.fdiv (44000) (5500))) + ((125 * (Int.fdiv (44000) (5500))) * (Int.fdiv ((Int.fdiv ((Int.ofNat i_1)) (5))) (25)))) + ((25 * (Int.fdiv (44000) (5500))) * (Int.fmod ((Int.ofNat i_1)) (5)))) + ((Int.fdiv (44000) (5500)) * (Int.fmod ((Int.fdiv ((Int.ofNat i_1)) (5))) (25))))) (44000))) + (2 * (Int.fmod (((((3000 * (Int.fdiv (44000) (5500))) + ((125 * (Int.fdiv (44000) (5500))) * (Int.fdiv ((Int.fdiv ((Int.ofNat i_1)) (5))) (25)))) + ((25 * (Int.fdiv (44000) (5500))) * (Int.fmod ((Int.ofNat i_1)) (5)))) + ((Int.fdiv (44000) (5500)) * (Int.fmod ((Int.fdiv ((Int.ofNat i_1)) (5))) (25))))) (44000))))
  let w_186_0 := witness.w_186_0
  let w_188_0 := witness.w_188_0
  let w_189_0 := witness.w_189_0
  let w_190_0 := witness.w_190_0
  let w_191_0 := witness.w_191_0
  let w_191_1 := witness.w_191_1
  let w_192_0 := witness.w_192_0
  let w_193_0 := witness.w_193_0
  let w_194_0 : mxxMat2 := MxxRuntime.matrixAdd w_192_0 w_193_0
  let w_195_0 := witness.w_195_0
  let w_196_0 := witness.w_196_0
  let w_197_0 : mxxMat2 := MxxRuntime.matrixAdd w_195_0 w_196_0
  let w_198_0 := witness.w_198_0
  let w_198_1 := witness.w_198_1
  let w_199_0 := witness.w_199_0
  let w_200_0 := witness.w_200_0
  let w_201_0 := witness.w_201_0
  let w_202_0 := witness.w_202_0
  let w_203_0 := witness.w_203_0
  let w_203_1 := witness.w_203_1
  let w_203_2 := witness.w_203_2
  let w_203_3 := witness.w_203_3
  let w_204_0 := witness.w_204_0
  let w_204_1 := witness.w_204_1
  let w_205_0 := witness.w_205_0
  let w_206_0 := witness.w_206_0
  let w_207_0 : mxxMat2 := MxxRuntime.matrixAdd w_205_0 w_206_0
  let w_208_0 := witness.w_208_0
  let w_209_0 := witness.w_209_0
  let w_210_0 : mxxMat2 := MxxRuntime.matrixAdd w_208_0 w_209_0
  let w_211_0 := witness.w_211_0
  let w_211_1 := witness.w_211_1
  let w_212_0 := witness.w_212_0
  let w_213_0 := witness.w_213_0
  let w_215_0 : Int := ((2 * (Int.fdiv (((((3000 * (Int.fdiv (44000) (5500))) + ((125 * (Int.fdiv (44000) (5500))) * (Int.fdiv ((Int.fdiv ((Int.ofNat i_1)) (5))) (25)))) + ((25 * (Int.fdiv (44000) (5500))) * (Int.fmod ((Int.ofNat i_1)) (5)))) + ((Int.fdiv (44000) (5500)) * (Int.fmod ((Int.fdiv ((Int.ofNat i_1)) (5))) (25))))) (44000))) + (2 * (Int.fmod (((((3000 * (Int.fdiv (44000) (5500))) + ((125 * (Int.fdiv (44000) (5500))) * (Int.fdiv ((Int.fdiv ((Int.ofNat i_1)) (5))) (25)))) + ((25 * (Int.fdiv (44000) (5500))) * (Int.fmod ((Int.ofNat i_1)) (5)))) + ((Int.fdiv (44000) (5500)) * (Int.fmod ((Int.fdiv ((Int.ofNat i_1)) (5))) (25))))) (44000))))
  let w_216_0 := witness.w_216_0
  let w_218_0 := witness.w_218_0
  let w_219_0 := witness.w_219_0
  let w_220_0 := witness.w_220_0
  let w_221_0 := witness.w_221_0
  let w_221_1 := witness.w_221_1
  let w_222_0 := witness.w_222_0
  let w_223_0 := witness.w_223_0
  let w_224_0 : mxxMat2 := MxxRuntime.matrixAdd w_222_0 w_223_0
  let w_225_0 := witness.w_225_0
  let w_226_0 := witness.w_226_0
  let w_227_0 : mxxMat2 := MxxRuntime.matrixAdd w_225_0 w_226_0
  let w_228_0 := witness.w_228_0
  let w_228_1 := witness.w_228_1
  let w_229_0 := witness.w_229_0
  let w_230_0 := witness.w_230_0
  let w_231_0 := witness.w_231_0
  let w_232_0 := witness.w_232_0
  let w_233_0 := witness.w_233_0
  let w_233_1 := witness.w_233_1
  let w_233_2 := witness.w_233_2
  let w_233_3 := witness.w_233_3
  let w_238_0 := witness.w_238_0
  let w_238_1 := witness.w_238_1
  let w_238_2 := witness.w_238_2
  let w_238_3 := witness.w_238_3
  let w_239_0 : Int := (Int.fmod (((((3000 * (Int.fdiv (44000) (5500))) + ((125 * (Int.fdiv (44000) (5500))) * (Int.fdiv ((Int.fdiv ((Int.ofNat i_1)) (5))) (25)))) + ((25 * (Int.fdiv (44000) (5500))) * (Int.fmod ((Int.ofNat i_1)) (5)))) + ((Int.fdiv (44000) (5500)) * (Int.fmod ((Int.fdiv ((Int.ofNat i_1)) (5))) (25))))) (8))
  let w_240_0 : mxxMat1 := MxxRuntime.multiplyMonomial w_238_0 w_239_0
  let w_241_0 : Int := (Int.fmod (((((3000 * (Int.fdiv (44000) (5500))) + ((125 * (Int.fdiv (44000) (5500))) * (Int.fdiv ((Int.fdiv ((Int.ofNat i_1)) (5))) (25)))) + ((25 * (Int.fdiv (44000) (5500))) * (Int.fmod ((Int.ofNat i_1)) (5)))) + ((Int.fdiv (44000) (5500)) * (Int.fmod ((Int.fdiv ((Int.ofNat i_1)) (5))) (25))))) (8))
  let w_242_0 : mxxMat1 := MxxRuntime.multiplyMonomial w_238_1 w_241_0
  let w_243_0 : Int := (Int.fmod (((((3000 * (Int.fdiv (44000) (5500))) + ((125 * (Int.fdiv (44000) (5500))) * (Int.fdiv ((Int.fdiv ((Int.ofNat i_1)) (5))) (25)))) + ((25 * (Int.fdiv (44000) (5500))) * (Int.fmod ((Int.ofNat i_1)) (5)))) + ((Int.fdiv (44000) (5500)) * (Int.fmod ((Int.fdiv ((Int.ofNat i_1)) (5))) (25))))) (8))
  let w_244_0 : mxxMat1 := MxxRuntime.multiplyMonomial w_238_2 w_243_0
  let w_245_0 : Int := (Int.fmod (((((3000 * (Int.fdiv (44000) (5500))) + ((125 * (Int.fdiv (44000) (5500))) * (Int.fdiv ((Int.fdiv ((Int.ofNat i_1)) (5))) (25)))) + ((25 * (Int.fdiv (44000) (5500))) * (Int.fmod ((Int.ofNat i_1)) (5)))) + ((Int.fdiv (44000) (5500)) * (Int.fmod ((Int.fdiv ((Int.ofNat i_1)) (5))) (25))))) (8))
  let w_246_0 : mxxMat1 := MxxRuntime.multiplyMonomial w_238_3 w_245_0
  let w_247_0 := witness.w_247_0
  let w_247_1 := witness.w_247_1
  let w_247_2 := witness.w_247_2
  let w_247_3 := witness.w_247_3
  let w_248_0 : mxxMat3 := (MxxRuntime.liftInteger ((8) ^ (Int.toNat (0))) : mxxMat3)
  let w_249_0 : mxxMat3 := MxxRuntime.matrixScale (mxxNat1) w_248_0
  let w_250_0 := witness.w_250_0
  let w_251_0 := witness.w_251_0
  let w_252_0 := witness.w_252_0
  let w_253_0 : mxxMat3 := MxxRuntime.matrixMul w_247_1 w_252_0
  let w_254_0 : mxxMat3 := MxxRuntime.matrixAdd w_162_0 w_253_0
  let w_255_0 := witness.w_255_0
  let w_256_0 := witness.w_256_0
  let w_257_0 : mxxMat3 := MxxRuntime.matrixMul w_256_0 w_32_0
  let w_258_0 := witness.w_258_0
  let w_259_0 := witness.w_259_0
  let w_260_0 := witness.w_260_0
  let w_261_0 : mxxMat3 := MxxRuntime.matrixMul w_260_0 w_58_0
  let w_262_0 : mxxMat3 := MxxRuntime.matrixSub w_257_0 w_261_0
  let w_263_0 : mxxMat1 := MxxRuntime.matrixMul w_152_3 w_156_0
  let w_264_0 : mxxMat3 := MxxRuntime.matrixMul w_263_0 w_160_0
  let w_265_0 : mxxMat3 := MxxRuntime.matrixAdd w_262_0 w_264_0
  let w_266_0 : mxxMat3 := MxxRuntime.matrixMul w_247_3 w_252_0
  let w_267_0 : mxxMat3 := MxxRuntime.matrixAdd w_265_0 w_266_0
  let w_268_0 := witness.w_268_0
  let w_269_0 := witness.w_269_0
  parallel_parallel_generatedRoot_100_195.constraints_0 hashModel i_0 i_1 w_0_0 w_2_0 w_4_0 w_5_0 w_19_0 w_1_0 w_3_0 w_6_0 w_7_0 w_9_0 w_11_0 w_17_0 w_18_0 w_20_0 w_21_0 w_22_0 w_23_0 w_24_0 w_25_0 w_26_0 w_27_0 ∧
    parallel_parallel_generatedRoot_100_195.constraints_1 backend hashModel params i_0 i_1 w_4_0 w_5_0 w_40_0 w_41_0 w_42_0 w_43_0 w_44_0 w_45_0 w_46_0 w_6_0 w_18_0 w_27_0 w_28_0 w_29_0 w_30_0 w_31_0 w_32_0 w_34_0 w_38_0 w_39_0 w_47_0 w_47_1 w_47_2 w_47_3 w_48_0 w_49_0 w_50_0 w_51_0 w_52_0 w_53_0 ∧
    parallel_parallel_generatedRoot_100_195.constraints_2 backend i_1 w_55_0 w_56_0 w_57_0 w_58_0 ∧
    parallel_parallel_generatedRoot_100_195.constraints_3 backend hashModel params i_0 i_1 w_5_0 w_63_0 w_68_0 w_66_0 w_67_0 w_71_0 w_72_0 w_73_0 w_73_1 w_74_0 w_75_0 w_76_0 w_77_0 w_78_0 w_79_0 w_80_0 w_80_1 ∧
    parallel_parallel_generatedRoot_100_195.constraints_4 w_84_0 w_80_0 w_81_0 w_83_0 w_85_0 w_86_0 ∧
    parallel_parallel_generatedRoot_100_195.constraints_5 backend hashModel params i_0 i_1 w_82_0 w_87_0 w_80_1 w_81_0 w_83_0 w_85_0 w_86_0 w_88_0 w_89_0 w_90_0 w_91_0 w_91_1 w_92_0 w_93_0 w_94_0 w_95_0 w_96_0 w_97_0 w_98_0 w_98_1 w_99_0 ∧
    parallel_parallel_generatedRoot_100_195.constraints_6 backend hashModel params i_0 i_1 w_5_0 w_68_0 w_69_0 w_82_0 w_84_0 w_87_0 w_67_0 w_98_0 w_98_1 w_99_0 w_100_0 w_101_0 w_102_0 w_103_0 w_103_1 w_103_2 w_103_3 w_104_0 w_104_1 w_105_0 w_106_0 w_107_0 w_108_0 w_109_0 w_110_0 w_111_0 w_111_1 ∧
    parallel_parallel_generatedRoot_100_195.constraints_7 w_114_0 w_111_0 w_112_0 w_113_0 w_115_0 w_116_0 ∧
    parallel_parallel_generatedRoot_100_195.constraints_8 backend hashModel params i_0 i_1 w_82_0 w_117_0 w_111_1 w_112_0 w_113_0 w_115_0 w_116_0 w_118_0 w_119_0 w_120_0 w_121_0 w_121_1 w_122_0 w_123_0 w_124_0 w_125_0 w_126_0 w_127_0 w_128_0 w_128_1 w_129_0 ∧
    parallel_parallel_generatedRoot_100_195.constraints_9 backend hashModel params i_0 i_1 w_5_0 w_63_0 w_64_0 w_82_0 w_114_0 w_117_0 w_134_0 w_135_0 w_136_0 w_137_0 w_139_0 w_140_0 w_141_0 w_142_0 w_61_0 w_62_0 w_103_0 w_103_1 w_103_2 w_103_3 w_128_0 w_128_1 w_129_0 w_130_0 w_131_0 w_132_0 w_133_0 w_133_1 w_133_2 w_133_3 w_138_0 w_138_1 w_138_2 w_138_3 w_143_0 w_143_1 w_143_2 w_143_3 ∧
    parallel_parallel_generatedRoot_100_195.constraints_10 backend hashModel params i_0 i_1 w_5_0 w_63_0 w_64_0 w_68_0 w_69_0 w_82_0 w_84_0 w_87_0 w_114_0 w_117_0 w_134_0 w_135_0 w_136_0 w_137_0 w_139_0 w_140_0 w_141_0 w_142_0 w_145_0 w_147_0 w_149_0 w_151_0 w_152_0 w_152_1 w_152_2 w_152_3 w_153_0 w_154_0 ∧
    parallel_parallel_generatedRoot_100_195.constraints_11 backend i_1 w_164_0 w_154_0 w_155_0 w_156_0 w_158_0 w_159_0 w_160_0 w_167_0 w_168_0 ∧
    parallel_parallel_generatedRoot_100_195.constraints_12 backend hashModel params i_0 i_1 w_5_0 w_169_0 w_172_0 w_173_0 w_174_0 w_174_1 w_175_0 w_176_0 w_177_0 w_178_0 w_179_0 w_180_0 w_181_0 w_181_1 ∧
    parallel_parallel_generatedRoot_100_195.constraints_13 w_181_0 w_182_0 w_183_0 w_185_0 ∧
    parallel_parallel_generatedRoot_100_195.constraints_14 backend hashModel params i_0 i_1 w_82_0 w_184_0 w_187_0 w_181_1 w_182_0 w_183_0 w_185_0 w_186_0 w_188_0 w_189_0 w_190_0 w_191_0 w_191_1 w_192_0 w_193_0 w_194_0 w_195_0 w_196_0 w_197_0 w_198_0 w_198_1 ∧
    parallel_parallel_generatedRoot_100_195.constraints_15 backend hashModel params i_0 i_1 w_5_0 w_82_0 w_169_0 w_170_0 w_184_0 w_187_0 w_168_0 w_198_0 w_198_1 w_199_0 w_200_0 w_201_0 w_202_0 w_203_0 w_203_1 w_203_2 w_203_3 w_204_0 w_204_1 w_205_0 w_206_0 w_208_0 w_209_0 ∧
    parallel_parallel_generatedRoot_100_195.constraints_16 backend hashModel params i_0 i_1 w_204_0 w_204_1 w_207_0 w_210_0 w_211_0 w_211_1 w_212_0 w_213_0 ∧
    parallel_parallel_generatedRoot_100_195.constraints_17 backend hashModel params i_0 i_1 w_82_0 w_214_0 w_217_0 w_211_1 w_212_0 w_213_0 w_215_0 w_216_0 w_218_0 w_219_0 w_220_0 w_221_0 w_221_1 w_222_0 w_223_0 w_224_0 w_225_0 w_226_0 w_227_0 w_228_0 w_228_1 ∧
    parallel_parallel_generatedRoot_100_195.constraints_18 backend hashModel params i_0 i_1 w_5_0 w_82_0 w_164_0 w_165_0 w_214_0 w_217_0 w_234_0 w_235_0 w_236_0 w_237_0 w_163_0 w_203_0 w_203_1 w_203_2 w_203_3 w_228_0 w_228_1 w_229_0 w_230_0 w_231_0 w_232_0 w_233_0 w_233_1 w_233_2 w_233_3 w_238_0 w_238_1 w_238_2 w_238_3 ∧
    parallel_parallel_generatedRoot_100_195.constraints_19  ∧
    parallel_parallel_generatedRoot_100_195.constraints_20 backend hashModel params i_0 i_1 w_5_0 w_46_0 w_82_0 w_164_0 w_165_0 w_169_0 w_170_0 w_184_0 w_187_0 w_214_0 w_217_0 w_234_0 w_235_0 w_236_0 w_237_0 w_18_0 w_38_0 w_47_3 w_240_0 w_242_0 w_244_0 w_246_0 w_247_0 w_247_1 w_247_2 w_247_3 w_249_0 w_250_0 w_251_0 w_252_0 w_254_0 w_255_0 w_256_0 w_258_0 w_259_0 w_260_0 w_267_0 w_268_0 ∧
    parallel_parallel_generatedRoot_100_195.constraints_21 backend w_1_0 w_3_0 w_268_0 w_269_0 outputs

def parallel_parallel_generatedRoot_100_195 (backend : MxxRuntime.BackendContext) (hashModel : MxxRuntime.HashModel) (params : Params) (i_0 : Nat) (i_1 : Nat) (inputs : (parallel_parallel_generatedRoot_100_195.InputType)) (outputs : mxxMat7) : Prop :=
  ∃ witness : parallel_parallel_generatedRoot_100_195.Witness,
    parallel_parallel_generatedRoot_100_195.body backend hashModel params i_0 i_1 inputs outputs witness

abbrev scope_637.constraints_2 (hashModel : MxxRuntime.HashModel) (i_0 : Nat) (w_1_0 : ByteArray) (w_2_0 : Int) (w_0_0 : mxxMat2) (w_23_0 : mxxMat2) (w_24_0 : mxxMat1) (w_26_0 : mxxMat1) (w_28_0 : mxxMat3) (w_29_0 : mxxMat2) (outputs : mxxMat2 × mxxMat2 × Unit) : Prop :=
  (2) ≠ 0 ∧
  MxxRuntime.hashSample (hashModel) ([114, 110, 115, 45, 98, 103, 103, 47, 114, 111, 111, 116, 45, 105, 110, 112, 117, 116, 47, 100, 105, 111, 50, 47, 108, 97, 98, 101, 108, 45, 48]) ([.bytes [109, 101, 109, 98, 101, 114], .integer w_2_0, .bytes [100, 111, 109, 97, 105, 110], .u64Le ((Int.fdiv ((Int.ofNat i_0)) (2))), .bytes [99, 111, 109, 112, 111, 110, 101, 110, 116], .u64Le (2)]) (w_1_0) w_24_0 ∧
  (2) ≠ 0 ∧
  MxxRuntime.hashSample (hashModel) ([114, 110, 115, 45, 98, 103, 103, 47, 114, 111, 111, 116, 45, 105, 110, 112, 117, 116, 47, 100, 105, 111, 50, 47, 108, 97, 98, 101, 108, 45, 48]) ([.bytes [109, 101, 109, 98, 101, 114], .integer w_2_0, .bytes [100, 111, 109, 97, 105, 110], .u64Le ((Int.fdiv ((Int.ofNat i_0)) (2))), .bytes [99, 111, 109, 112, 111, 110, 101, 110, 116], .u64Le (3)]) (w_1_0) w_26_0 ∧
  MxxRuntime.tensorRuns w_0_0 w_28_0 w_29_0 ∧
  outputs = (w_23_0, (w_29_0, ()))

abbrev scope_637.constraints_1 (backend : MxxRuntime.BackendContext) (hashModel : MxxRuntime.HashModel) (i_0 : Nat) (i_2 : Nat) (w_1_0 : ByteArray) (w_2_0 : Int) (w_0_0 : mxxMat2) (w_4_0 : Int) (w_10_0 : mxxMat4) (w_11_0 : mxxMat4) (w_13_0 : mxxMat1) (w_14_0 : mxxMat1) (w_15_0 : mxxMat3) (w_16_0 : mxxMat1) (w_17_0 : mxxMat3) (w_18_0 : mxxMat3) (w_19_0 : mxxMat4) (w_20_0 : mxxMat4) (w_22_0 : mxxMat3) (w_23_0 : mxxMat2) : Prop :=
  MxxRuntime.compactCenteredRebaseRuns 2048 w_10_0 w_11_0 ∧
  (2) ≠ 0 ∧
  MxxRuntime.hashSample (hashModel) ([114, 110, 115, 45, 98, 103, 103, 47, 114, 111, 111, 116, 45, 105, 110, 112, 117, 116, 47, 100, 105, 111, 50, 47, 108, 97, 98, 101, 108, 45, 48]) ([.bytes [109, 101, 109, 98, 101, 114], .integer w_2_0, .bytes [100, 111, 109, 97, 105, 110], .u64Le ((Int.fdiv ((Int.ofNat i_0)) (2))), .bytes [99, 111, 109, 112, 111, 110, 101, 110, 116], .u64Le (1)]) (w_1_0) w_13_0 ∧
  (2) ≠ 0 ∧
  MxxRuntime.hashSample (hashModel) ([114, 110, 115, 45, 98, 103, 103, 47, 114, 111, 111, 116, 45, 105, 110, 112, 117, 116, 47, 100, 105, 111, 50, 47, 111, 110, 101, 45, 112, 114, 105, 118, 97, 116, 101]) ([.bytes [100, 111, 109, 97, 105, 110], .u64Le ((Int.fdiv ((Int.ofNat i_0)) (2))), .bytes [99, 111, 109, 112, 111, 110, 101, 110, 116], .u64Le (2)]) (w_1_0) w_14_0 ∧
  0 ≤ 0 ∧
  0 < 1 ∧
  1 ≤ 1 ∧
  (25) ≠ 0 ∧
  (25) ≠ 0 ∧
  0 ≤ (Int.fmod ((Int.ofNat i_2)) (25)) ∧
  (Int.fmod ((Int.ofNat i_2)) (25)) < (1 + (Int.fmod ((Int.ofNat i_2)) (25))) ∧
  (1 + (Int.fmod ((Int.ofNat i_2)) (25))) ≤ 25 ∧
  MxxRuntime.sliceMatrix w_14_0 0 1 (Int.fmod ((Int.ofNat i_2)) (25)) (1 + (Int.fmod ((Int.ofNat i_2)) (25))) w_15_0 ∧
  (2) ≠ 0 ∧
  MxxRuntime.hashSample (hashModel) ([114, 110, 115, 45, 98, 103, 103, 47, 114, 111, 111, 116, 45, 105, 110, 112, 117, 116, 47, 100, 105, 111, 50, 47, 111, 110, 101, 45, 112, 114, 105, 118, 97, 116, 101]) ([.bytes [100, 111, 109, 97, 105, 110], .u64Le ((Int.fdiv ((Int.ofNat i_0)) (2))), .bytes [99, 111, 109, 112, 111, 110, 101, 110, 116], .u64Le (3)]) (w_1_0) w_16_0 ∧
  0 ≤ 0 ∧
  0 < 1 ∧
  1 ≤ 1 ∧
  (25) ≠ 0 ∧
  (25) ≠ 0 ∧
  0 ≤ (Int.fmod ((Int.ofNat i_2)) (25)) ∧
  (Int.fmod ((Int.ofNat i_2)) (25)) < (1 + (Int.fmod ((Int.ofNat i_2)) (25))) ∧
  (1 + (Int.fmod ((Int.ofNat i_2)) (25))) ≤ 25 ∧
  MxxRuntime.sliceMatrix w_16_0 0 1 (Int.fmod ((Int.ofNat i_2)) (25)) (1 + (Int.fmod ((Int.ofNat i_2)) (25))) w_17_0 ∧
  0 ≤ w_4_0 ∧
  w_4_0 < 2 ∧
  2 = 2 ∧
  MxxRuntime.select w_4_0 [w_15_0, w_17_0] w_18_0 ∧
  MxxRuntime.gadgetDecomposeRuns backend 4096 25 w_18_0 w_19_0 ∧
  MxxRuntime.compactCenteredRebaseRuns 2048 w_19_0 w_20_0 ∧
  MxxRuntime.tensorRuns w_0_0 w_22_0 w_23_0

abbrev scope_637.constraints_0 (backend : MxxRuntime.BackendContext) (hashModel : MxxRuntime.HashModel) (i_0 : Nat) (i_2 : Nat) (w_1_0 : ByteArray) (w_2_0 : Int) (w_3_0 : mxxMat1) (w_4_0 : Int) (w_5_0 : mxxMat1) (w_6_0 : mxxMat3) (w_7_0 : mxxMat1) (w_8_0 : mxxMat3) (w_9_0 : mxxMat3) (w_10_0 : mxxMat4) : Prop :=
  0 ≤ ((Int.ofNat i_2)) ∧
  ((Int.ofNat i_2)) < 50 ∧
  (2) ≠ 0 ∧
  MxxRuntime.hashSample (hashModel) ([114, 110, 115, 45, 98, 103, 103, 47, 114, 111, 111, 116, 45, 105, 110, 112, 117, 116, 47, 100, 105, 111, 50, 47, 108, 97, 98, 101, 108, 45, 48]) ([.bytes [109, 101, 109, 98, 101, 114], .integer w_2_0, .bytes [100, 111, 109, 97, 105, 110], .u64Le ((Int.fdiv ((Int.ofNat i_0)) (2))), .bytes [99, 111, 109, 112, 111, 110, 101, 110, 116], .u64Le (0)]) (w_1_0) w_3_0 ∧
  (25) ≠ 0 ∧
  (2) ≠ 0 ∧
  MxxRuntime.hashSample (hashModel) ([114, 110, 115, 45, 98, 103, 103, 47, 114, 111, 111, 116, 45, 105, 110, 112, 117, 116, 47, 100, 105, 111, 50, 47, 111, 110, 101, 45, 112, 114, 105, 118, 97, 116, 101]) ([.bytes [100, 111, 109, 97, 105, 110], .u64Le ((Int.fdiv ((Int.ofNat i_0)) (2))), .bytes [99, 111, 109, 112, 111, 110, 101, 110, 116], .u64Le (0)]) (w_1_0) w_5_0 ∧
  0 ≤ 0 ∧
  0 < 1 ∧
  1 ≤ 1 ∧
  (25) ≠ 0 ∧
  (25) ≠ 0 ∧
  0 ≤ (Int.fmod ((Int.ofNat i_2)) (25)) ∧
  (Int.fmod ((Int.ofNat i_2)) (25)) < (1 + (Int.fmod ((Int.ofNat i_2)) (25))) ∧
  (1 + (Int.fmod ((Int.ofNat i_2)) (25))) ≤ 25 ∧
  MxxRuntime.sliceMatrix w_5_0 0 1 (Int.fmod ((Int.ofNat i_2)) (25)) (1 + (Int.fmod ((Int.ofNat i_2)) (25))) w_6_0 ∧
  (2) ≠ 0 ∧
  MxxRuntime.hashSample (hashModel) ([114, 110, 115, 45, 98, 103, 103, 47, 114, 111, 111, 116, 45, 105, 110, 112, 117, 116, 47, 100, 105, 111, 50, 47, 111, 110, 101, 45, 112, 114, 105, 118, 97, 116, 101]) ([.bytes [100, 111, 109, 97, 105, 110], .u64Le ((Int.fdiv ((Int.ofNat i_0)) (2))), .bytes [99, 111, 109, 112, 111, 110, 101, 110, 116], .u64Le (1)]) (w_1_0) w_7_0 ∧
  0 ≤ 0 ∧
  0 < 1 ∧
  1 ≤ 1 ∧
  (25) ≠ 0 ∧
  (25) ≠ 0 ∧
  0 ≤ (Int.fmod ((Int.ofNat i_2)) (25)) ∧
  (Int.fmod ((Int.ofNat i_2)) (25)) < (1 + (Int.fmod ((Int.ofNat i_2)) (25))) ∧
  (1 + (Int.fmod ((Int.ofNat i_2)) (25))) ≤ 25 ∧
  MxxRuntime.sliceMatrix w_7_0 0 1 (Int.fmod ((Int.ofNat i_2)) (25)) (1 + (Int.fmod ((Int.ofNat i_2)) (25))) w_8_0 ∧
  0 ≤ w_4_0 ∧
  w_4_0 < 2 ∧
  2 = 2 ∧
  MxxRuntime.select w_4_0 [w_6_0, w_8_0] w_9_0 ∧
  MxxRuntime.gadgetDecomposeRuns backend 4096 25 w_9_0 w_10_0

def scope_637 (backend : MxxRuntime.BackendContext) (hashModel : MxxRuntime.HashModel) (params : Params) (i_0 : Nat) (_ : Nat) (i_2 : Nat) (inputs : ByteArray × Int × Unit) (outputs : mxxMat2 × mxxMat2 × Unit) : Prop :=
  let _params := params
  let _backend := backend
  let w_1_0 : ByteArray := inputs.1
  let w_2_0 : Int := inputs.2.1
  let w_0_0 : mxxMat2 := (MxxRuntime.unitRow ((Int.ofNat i_2)) : mxxMat2)
  ∃ (w_3_0 : mxxMat1),
    let w_4_0 : Int := (Int.fdiv ((Int.ofNat i_2)) (25))
    ∃ (w_5_0 : mxxMat1),
      ∃ (w_6_0 : mxxMat3),
        ∃ (w_7_0 : mxxMat1),
          ∃ (w_8_0 : mxxMat3),
            ∃ (w_9_0 : mxxMat3),
              ∃ (w_10_0 : mxxMat4),
                ∃ (w_11_0 : mxxMat4),
                  let w_12_0 : mxxMat3 := MxxRuntime.matrixMul w_3_0 w_11_0
                  ∃ (w_13_0 : mxxMat1),
                    ∃ (w_14_0 : mxxMat1),
                      ∃ (w_15_0 : mxxMat3),
                        ∃ (w_16_0 : mxxMat1),
                          ∃ (w_17_0 : mxxMat3),
                            ∃ (w_18_0 : mxxMat3),
                              ∃ (w_19_0 : mxxMat4),
                                ∃ (w_20_0 : mxxMat4),
                                  let w_21_0 : mxxMat3 := MxxRuntime.matrixMul w_13_0 w_20_0
                                  let w_22_0 : mxxMat3 := MxxRuntime.matrixAdd w_12_0 w_21_0
                                  ∃ (w_23_0 : mxxMat2),
                                    ∃ (w_24_0 : mxxMat1),
                                      let w_25_0 : mxxMat3 := MxxRuntime.matrixMul w_24_0 w_11_0
                                      ∃ (w_26_0 : mxxMat1),
                                        let w_27_0 : mxxMat3 := MxxRuntime.matrixMul w_26_0 w_20_0
                                        let w_28_0 : mxxMat3 := MxxRuntime.matrixAdd w_25_0 w_27_0
                                        ∃ (w_29_0 : mxxMat2),
                                          scope_637.constraints_0 backend hashModel i_0 i_2 w_1_0 w_2_0 w_3_0 w_4_0 w_5_0 w_6_0 w_7_0 w_8_0 w_9_0 w_10_0 ∧
    scope_637.constraints_1 backend hashModel i_0 i_2 w_1_0 w_2_0 w_0_0 w_4_0 w_10_0 w_11_0 w_13_0 w_14_0 w_15_0 w_16_0 w_17_0 w_18_0 w_19_0 w_20_0 w_22_0 w_23_0 ∧
    scope_637.constraints_2 hashModel i_0 w_1_0 w_2_0 w_0_0 w_23_0 w_24_0 w_26_0 w_28_0 w_29_0 outputs

abbrev scope_1300.constraints_0 (w_1_0 : Fin 50 → mxxMat2) (w_8_0 : Fin 50 → mxxMat2) (w_4_0 : Int) (w_5_0 : mxxMat2) (w_6_0 : mxxMat2) (w_9_0 : mxxMat2) (w_10_0 : mxxMat2) (outputs : mxxMat2 × mxxMat2 × Unit) : Prop :=
  0 ≤ w_4_0 ∧
  w_4_0 < 50 ∧
  MxxRuntime.familyGetDynamic w_1_0 w_4_0 w_5_0 ∧
  0 ≤ w_4_0 ∧
  w_4_0 < 50 ∧
  MxxRuntime.familyGetDynamic w_8_0 w_4_0 w_9_0 ∧
  outputs = (w_6_0, (w_10_0, ()))

def scope_1300 (backend : MxxRuntime.BackendContext) (_ : MxxRuntime.HashModel) (params : Params) (_ : Nat) (_ : Nat) (i_2 : Nat) (inputs : mxxMat2 × mxxMat2 × (Fin 50 → mxxMat2) × (Fin 50 → mxxMat2) × Unit) (outputs : mxxMat2 × mxxMat2 × Unit) : Prop :=
  let _params := params
  let _backend := backend
  let w_0_0 : mxxMat2 := inputs.1
  let w_7_0 : mxxMat2 := inputs.2.1
  let w_1_0 : Fin 50 → mxxMat2 := inputs.2.2.1
  let w_8_0 : Fin 50 → mxxMat2 := inputs.2.2.2.1
  let w_2_0 : Int := (Int.ofNat i_2)
  let w_3_0 : Int := 2
  let w_4_0 : Int := (w_2_0 + w_3_0)
  ∃ (w_5_0 : mxxMat2),
    let w_6_0 : mxxMat2 := MxxRuntime.matrixAdd w_0_0 w_5_0
    ∃ (w_9_0 : mxxMat2),
      let w_10_0 : mxxMat2 := MxxRuntime.matrixAdd w_7_0 w_9_0
      scope_1300.constraints_0 w_1_0 w_8_0 w_4_0 w_5_0 w_6_0 w_9_0 w_10_0 outputs

abbrev scope_638.constraints_2 (backend : MxxRuntime.BackendContext) (i_2 : Nat) (w_13_0 : mxxMat1) (w_15_0 : mxxMat1) (w_0_0 : mxxMat2) (w_2_0 : Int) (w_9_0 : mxxMat4) (w_10_0 : mxxMat4) (w_14_0 : mxxMat3) (w_16_0 : mxxMat3) (w_17_0 : mxxMat3) (w_18_0 : mxxMat4) (w_19_0 : mxxMat4) (w_21_0 : mxxMat3) (w_22_0 : mxxMat2) (w_27_0 : mxxMat3) (w_28_0 : mxxMat2) (outputs : mxxMat2 × mxxMat2 × Unit) : Prop :=
  MxxRuntime.compactCenteredRebaseRuns 2048 w_9_0 w_10_0 ∧
  0 ≤ 0 ∧
  0 < 1 ∧
  1 ≤ 1 ∧
  (25) ≠ 0 ∧
  (25) ≠ 0 ∧
  0 ≤ (Int.fmod ((Int.ofNat i_2)) (25)) ∧
  (Int.fmod ((Int.ofNat i_2)) (25)) < (1 + (Int.fmod ((Int.ofNat i_2)) (25))) ∧
  (1 + (Int.fmod ((Int.ofNat i_2)) (25))) ≤ 25 ∧
  MxxRuntime.sliceMatrix w_13_0 0 1 (Int.fmod ((Int.ofNat i_2)) (25)) (1 + (Int.fmod ((Int.ofNat i_2)) (25))) w_14_0 ∧
  0 ≤ 0 ∧
  0 < 1 ∧
  1 ≤ 1 ∧
  (25) ≠ 0 ∧
  (25) ≠ 0 ∧
  0 ≤ (Int.fmod ((Int.ofNat i_2)) (25)) ∧
  (Int.fmod ((Int.ofNat i_2)) (25)) < (1 + (Int.fmod ((Int.ofNat i_2)) (25))) ∧
  (1 + (Int.fmod ((Int.ofNat i_2)) (25))) ≤ 25 ∧
  MxxRuntime.sliceMatrix w_15_0 0 1 (Int.fmod ((Int.ofNat i_2)) (25)) (1 + (Int.fmod ((Int.ofNat i_2)) (25))) w_16_0 ∧
  0 ≤ w_2_0 ∧
  w_2_0 < 2 ∧
  2 = 2 ∧
  MxxRuntime.select w_2_0 [w_14_0, w_16_0] w_17_0 ∧
  MxxRuntime.gadgetDecomposeRuns backend 4096 25 w_17_0 w_18_0 ∧
  MxxRuntime.compactCenteredRebaseRuns 2048 w_18_0 w_19_0 ∧
  MxxRuntime.tensorRuns w_0_0 w_21_0 w_22_0 ∧
  MxxRuntime.tensorRuns w_0_0 w_27_0 w_28_0 ∧
  outputs = (w_22_0, (w_28_0, ()))

abbrev scope_638.constraints_1 (backend : MxxRuntime.BackendContext) (hashModel : MxxRuntime.HashModel) (i_0 : Nat) (i_1 : Nat) (i_2 : Nat) (w_3_0 : ByteArray) (w_2_0 : Int) (w_5_0 : mxxMat3) (w_6_0 : mxxMat1) (w_7_0 : mxxMat3) (w_8_0 : mxxMat3) (w_9_0 : mxxMat4) : Prop :=
  (1100) ≠ 0 ∧
  (5) ≠ 0 ∧
  (25) ≠ 0 ∧
  (1100) ≠ 0 ∧
  (5) ≠ 0 ∧
  (25) ≠ 0 ∧
  (8800) ≠ 0 ∧
  (1100) ≠ 0 ∧
  (1100) ≠ 0 ∧
  (5) ≠ 0 ∧
  (25) ≠ 0 ∧
  (1100) ≠ 0 ∧
  (5) ≠ 0 ∧
  (25) ≠ 0 ∧
  (8800) ≠ 0 ∧
  (2) ≠ 0 ∧
  (2) ≠ 0 ∧
  MxxRuntime.hashSample (hashModel) ([114, 110, 115, 45, 98, 103, 103, 47, 114, 104, 115, 47, 82, 104, 115, 73, 100, 40, 51, 41, 47, 48, 47, 49]) ([.bytes [112, 97, 114, 97, 109, 101, 116, 101, 114, 115], .decimal (mxxNat4), .bytes [112, 114, 111, 103, 114, 97, 109], .decimal (mxxNat6), .bytes [109, 101, 109, 98, 101, 114], .integer (((2 * (Int.fdiv ((((1000 * (Int.fdiv (8800) (1100))) + ((25 * (Int.fdiv (8800) (1100))) * (Int.fdiv ((Int.fdiv ((Int.ofNat i_1)) (5))) (25)))) + ((Int.fdiv (8800) (1100)) * (Int.fmod ((Int.fdiv ((Int.ofNat i_1)) (5))) (25))))) (8800))) + (2 * (Int.fmod ((((1000 * (Int.fdiv (8800) (1100))) + ((25 * (Int.fdiv (8800) (1100))) * (Int.fdiv ((Int.fdiv ((Int.ofNat i_1)) (5))) (25)))) + ((Int.fdiv (8800) (1100)) * (Int.fmod ((Int.fdiv ((Int.ofNat i_1)) (5))) (25))))) (8800))))), .bytes [100, 111, 109, 97, 105, 110], .u64Le ((Int.fdiv ((Int.ofNat i_0)) (2))), .u64Le ((Int.fmod ((Int.ofNat i_0)) (2))), .bytes [99, 111, 109, 112, 111, 110, 101, 110, 116], .u64Le (1)]) (w_3_0) w_6_0 ∧
  0 ≤ 0 ∧
  0 < 1 ∧
  1 ≤ 1 ∧
  (25) ≠ 0 ∧
  (25) ≠ 0 ∧
  0 ≤ (Int.fmod ((Int.ofNat i_2)) (25)) ∧
  (Int.fmod ((Int.ofNat i_2)) (25)) < (1 + (Int.fmod ((Int.ofNat i_2)) (25))) ∧
  (1 + (Int.fmod ((Int.ofNat i_2)) (25))) ≤ 25 ∧
  MxxRuntime.sliceMatrix w_6_0 0 1 (Int.fmod ((Int.ofNat i_2)) (25)) (1 + (Int.fmod ((Int.ofNat i_2)) (25))) w_7_0 ∧
  0 ≤ w_2_0 ∧
  w_2_0 < 2 ∧
  2 = 2 ∧
  MxxRuntime.select w_2_0 [w_5_0, w_7_0] w_8_0 ∧
  MxxRuntime.gadgetDecomposeRuns backend 4096 25 w_8_0 w_9_0

abbrev scope_638.constraints_0 (hashModel : MxxRuntime.HashModel) (i_0 : Nat) (i_1 : Nat) (i_2 : Nat) (w_3_0 : ByteArray) (w_4_0 : mxxMat1) (w_5_0 : mxxMat3) : Prop :=
  0 ≤ ((Int.ofNat i_2)) ∧
  ((Int.ofNat i_2)) < 50 ∧
  (25) ≠ 0 ∧
  (1100) ≠ 0 ∧
  (1100) ≠ 0 ∧
  (5) ≠ 0 ∧
  (25) ≠ 0 ∧
  (1100) ≠ 0 ∧
  (5) ≠ 0 ∧
  (25) ≠ 0 ∧
  (8800) ≠ 0 ∧
  (1100) ≠ 0 ∧
  (1100) ≠ 0 ∧
  (5) ≠ 0 ∧
  (25) ≠ 0 ∧
  (1100) ≠ 0 ∧
  (5) ≠ 0 ∧
  (25) ≠ 0 ∧
  (8800) ≠ 0 ∧
  (2) ≠ 0 ∧
  (2) ≠ 0 ∧
  MxxRuntime.hashSample (hashModel) ([114, 110, 115, 45, 98, 103, 103, 47, 114, 104, 115, 47, 82, 104, 115, 73, 100, 40, 51, 41, 47, 48, 47, 49]) ([.bytes [112, 97, 114, 97, 109, 101, 116, 101, 114, 115], .decimal (mxxNat4), .bytes [112, 114, 111, 103, 114, 97, 109], .decimal (mxxNat6), .bytes [109, 101, 109, 98, 101, 114], .integer (((2 * (Int.fdiv ((((1000 * (Int.fdiv (8800) (1100))) + ((25 * (Int.fdiv (8800) (1100))) * (Int.fdiv ((Int.fdiv ((Int.ofNat i_1)) (5))) (25)))) + ((Int.fdiv (8800) (1100)) * (Int.fmod ((Int.fdiv ((Int.ofNat i_1)) (5))) (25))))) (8800))) + (2 * (Int.fmod ((((1000 * (Int.fdiv (8800) (1100))) + ((25 * (Int.fdiv (8800) (1100))) * (Int.fdiv ((Int.fdiv ((Int.ofNat i_1)) (5))) (25)))) + ((Int.fdiv (8800) (1100)) * (Int.fmod ((Int.fdiv ((Int.ofNat i_1)) (5))) (25))))) (8800))))), .bytes [100, 111, 109, 97, 105, 110], .u64Le ((Int.fdiv ((Int.ofNat i_0)) (2))), .u64Le ((Int.fmod ((Int.ofNat i_0)) (2))), .bytes [99, 111, 109, 112, 111, 110, 101, 110, 116], .u64Le (0)]) (w_3_0) w_4_0 ∧
  0 ≤ 0 ∧
  0 < 1 ∧
  1 ≤ 1 ∧
  (25) ≠ 0 ∧
  (25) ≠ 0 ∧
  0 ≤ (Int.fmod ((Int.ofNat i_2)) (25)) ∧
  (Int.fmod ((Int.ofNat i_2)) (25)) < (1 + (Int.fmod ((Int.ofNat i_2)) (25))) ∧
  (1 + (Int.fmod ((Int.ofNat i_2)) (25))) ≤ 25 ∧
  MxxRuntime.sliceMatrix w_4_0 0 1 (Int.fmod ((Int.ofNat i_2)) (25)) (1 + (Int.fmod ((Int.ofNat i_2)) (25))) w_5_0 ∧
  (1100) ≠ 0

def scope_638 (backend : MxxRuntime.BackendContext) (hashModel : MxxRuntime.HashModel) (params : Params) (i_0 : Nat) (i_1 : Nat) (i_2 : Nat) (inputs : mxxMat1 × ByteArray × mxxMat1 × mxxMat1 × mxxMat1 × mxxMat1 × mxxMat1 × Unit) (outputs : mxxMat2 × mxxMat2 × Unit) : Prop :=
  let _params := params
  let _backend := backend
  let w_1_0 : mxxMat1 := inputs.1
  let w_3_0 : ByteArray := inputs.2.1
  let w_12_0 : mxxMat1 := inputs.2.2.1
  let w_13_0 : mxxMat1 := inputs.2.2.2.1
  let w_15_0 : mxxMat1 := inputs.2.2.2.2.1
  let w_23_0 : mxxMat1 := inputs.2.2.2.2.2.1
  let w_25_0 : mxxMat1 := inputs.2.2.2.2.2.2.1
  let w_0_0 : mxxMat2 := (MxxRuntime.unitRow ((Int.ofNat i_2)) : mxxMat2)
  let w_2_0 : Int := (Int.fdiv ((Int.ofNat i_2)) (25))
  ∃ (w_4_0 : mxxMat1),
    ∃ (w_5_0 : mxxMat3),
      ∃ (w_6_0 : mxxMat1),
        ∃ (w_7_0 : mxxMat3),
          ∃ (w_8_0 : mxxMat3),
            ∃ (w_9_0 : mxxMat4),
              ∃ (w_10_0 : mxxMat4),
                let w_11_0 : mxxMat3 := MxxRuntime.matrixMul w_1_0 w_10_0
                ∃ (w_14_0 : mxxMat3),
                  ∃ (w_16_0 : mxxMat3),
                    ∃ (w_17_0 : mxxMat3),
                      ∃ (w_18_0 : mxxMat4),
                        ∃ (w_19_0 : mxxMat4),
                          let w_20_0 : mxxMat3 := MxxRuntime.matrixMul w_12_0 w_19_0
                          let w_21_0 : mxxMat3 := MxxRuntime.matrixAdd w_11_0 w_20_0
                          ∃ (w_22_0 : mxxMat2),
                            let w_24_0 : mxxMat3 := MxxRuntime.matrixMul w_23_0 w_10_0
                            let w_26_0 : mxxMat3 := MxxRuntime.matrixMul w_25_0 w_19_0
                            let w_27_0 : mxxMat3 := MxxRuntime.matrixAdd w_24_0 w_26_0
                            ∃ (w_28_0 : mxxMat2),
                              scope_638.constraints_0 hashModel i_0 i_1 i_2 w_3_0 w_4_0 w_5_0 ∧
    scope_638.constraints_1 backend hashModel i_0 i_1 i_2 w_3_0 w_2_0 w_5_0 w_6_0 w_7_0 w_8_0 w_9_0 ∧
    scope_638.constraints_2 backend i_2 w_13_0 w_15_0 w_0_0 w_2_0 w_9_0 w_10_0 w_14_0 w_16_0 w_17_0 w_18_0 w_19_0 w_21_0 w_22_0 w_27_0 w_28_0 outputs

abbrev scope_1301.constraints_0 (w_1_0 : Fin 50 → mxxMat2) (w_8_0 : Fin 50 → mxxMat2) (w_4_0 : Int) (w_5_0 : mxxMat2) (w_6_0 : mxxMat2) (w_9_0 : mxxMat2) (w_10_0 : mxxMat2) (outputs : mxxMat2 × mxxMat2 × Unit) : Prop :=
  0 ≤ w_4_0 ∧
  w_4_0 < 50 ∧
  MxxRuntime.familyGetDynamic w_1_0 w_4_0 w_5_0 ∧
  0 ≤ w_4_0 ∧
  w_4_0 < 50 ∧
  MxxRuntime.familyGetDynamic w_8_0 w_4_0 w_9_0 ∧
  outputs = (w_6_0, (w_10_0, ()))

def scope_1301 (backend : MxxRuntime.BackendContext) (_ : MxxRuntime.HashModel) (params : Params) (_ : Nat) (_ : Nat) (i_2 : Nat) (inputs : mxxMat2 × mxxMat2 × (Fin 50 → mxxMat2) × (Fin 50 → mxxMat2) × Unit) (outputs : mxxMat2 × mxxMat2 × Unit) : Prop :=
  let _params := params
  let _backend := backend
  let w_0_0 : mxxMat2 := inputs.1
  let w_7_0 : mxxMat2 := inputs.2.1
  let w_1_0 : Fin 50 → mxxMat2 := inputs.2.2.1
  let w_8_0 : Fin 50 → mxxMat2 := inputs.2.2.2.1
  let w_2_0 : Int := (Int.ofNat i_2)
  let w_3_0 : Int := 2
  let w_4_0 : Int := (w_2_0 + w_3_0)
  ∃ (w_5_0 : mxxMat2),
    let w_6_0 : mxxMat2 := MxxRuntime.matrixAdd w_0_0 w_5_0
    ∃ (w_9_0 : mxxMat2),
      let w_10_0 : mxxMat2 := MxxRuntime.matrixAdd w_7_0 w_9_0
      scope_1301.constraints_0 w_1_0 w_8_0 w_4_0 w_5_0 w_6_0 w_9_0 w_10_0 outputs

abbrev scope_805.constraints_2 (hashModel : MxxRuntime.HashModel) (i_0 : Nat) (w_1_0 : ByteArray) (w_2_0 : Int) (w_0_0 : mxxMat2) (w_23_0 : mxxMat2) (w_24_0 : mxxMat1) (w_26_0 : mxxMat1) (w_28_0 : mxxMat3) (w_29_0 : mxxMat2) (outputs : mxxMat2 × mxxMat2 × Unit) : Prop :=
  (2) ≠ 0 ∧
  MxxRuntime.hashSample (hashModel) ([114, 110, 115, 45, 98, 103, 103, 47, 114, 111, 111, 116, 45, 105, 110, 112, 117, 116, 47, 100, 105, 111, 50, 47, 108, 97, 98, 101, 108, 45, 48]) ([.bytes [109, 101, 109, 98, 101, 114], .integer w_2_0, .bytes [100, 111, 109, 97, 105, 110], .u64Le ((Int.fdiv ((Int.ofNat i_0)) (2))), .bytes [99, 111, 109, 112, 111, 110, 101, 110, 116], .u64Le (2)]) (w_1_0) w_24_0 ∧
  (2) ≠ 0 ∧
  MxxRuntime.hashSample (hashModel) ([114, 110, 115, 45, 98, 103, 103, 47, 114, 111, 111, 116, 45, 105, 110, 112, 117, 116, 47, 100, 105, 111, 50, 47, 108, 97, 98, 101, 108, 45, 48]) ([.bytes [109, 101, 109, 98, 101, 114], .integer w_2_0, .bytes [100, 111, 109, 97, 105, 110], .u64Le ((Int.fdiv ((Int.ofNat i_0)) (2))), .bytes [99, 111, 109, 112, 111, 110, 101, 110, 116], .u64Le (3)]) (w_1_0) w_26_0 ∧
  MxxRuntime.tensorRuns w_0_0 w_28_0 w_29_0 ∧
  outputs = (w_23_0, (w_29_0, ()))

abbrev scope_805.constraints_1 (backend : MxxRuntime.BackendContext) (hashModel : MxxRuntime.HashModel) (i_0 : Nat) (i_3 : Nat) (w_1_0 : ByteArray) (w_2_0 : Int) (w_0_0 : mxxMat2) (w_4_0 : Int) (w_10_0 : mxxMat4) (w_11_0 : mxxMat4) (w_13_0 : mxxMat1) (w_14_0 : mxxMat1) (w_15_0 : mxxMat3) (w_16_0 : mxxMat1) (w_17_0 : mxxMat3) (w_18_0 : mxxMat3) (w_19_0 : mxxMat4) (w_20_0 : mxxMat4) (w_22_0 : mxxMat3) (w_23_0 : mxxMat2) : Prop :=
  MxxRuntime.compactCenteredRebaseRuns 2048 w_10_0 w_11_0 ∧
  (2) ≠ 0 ∧
  MxxRuntime.hashSample (hashModel) ([114, 110, 115, 45, 98, 103, 103, 47, 114, 111, 111, 116, 45, 105, 110, 112, 117, 116, 47, 100, 105, 111, 50, 47, 108, 97, 98, 101, 108, 45, 48]) ([.bytes [109, 101, 109, 98, 101, 114], .integer w_2_0, .bytes [100, 111, 109, 97, 105, 110], .u64Le ((Int.fdiv ((Int.ofNat i_0)) (2))), .bytes [99, 111, 109, 112, 111, 110, 101, 110, 116], .u64Le (1)]) (w_1_0) w_13_0 ∧
  (2) ≠ 0 ∧
  MxxRuntime.hashSample (hashModel) ([114, 110, 115, 45, 98, 103, 103, 47, 114, 111, 111, 116, 45, 105, 110, 112, 117, 116, 47, 100, 105, 111, 50, 47, 111, 110, 101, 45, 112, 114, 105, 118, 97, 116, 101]) ([.bytes [100, 111, 109, 97, 105, 110], .u64Le ((Int.fdiv ((Int.ofNat i_0)) (2))), .bytes [99, 111, 109, 112, 111, 110, 101, 110, 116], .u64Le (2)]) (w_1_0) w_14_0 ∧
  0 ≤ 0 ∧
  0 < 1 ∧
  1 ≤ 1 ∧
  (25) ≠ 0 ∧
  (25) ≠ 0 ∧
  0 ≤ (Int.fmod ((Int.ofNat i_3)) (25)) ∧
  (Int.fmod ((Int.ofNat i_3)) (25)) < (1 + (Int.fmod ((Int.ofNat i_3)) (25))) ∧
  (1 + (Int.fmod ((Int.ofNat i_3)) (25))) ≤ 25 ∧
  MxxRuntime.sliceMatrix w_14_0 0 1 (Int.fmod ((Int.ofNat i_3)) (25)) (1 + (Int.fmod ((Int.ofNat i_3)) (25))) w_15_0 ∧
  (2) ≠ 0 ∧
  MxxRuntime.hashSample (hashModel) ([114, 110, 115, 45, 98, 103, 103, 47, 114, 111, 111, 116, 45, 105, 110, 112, 117, 116, 47, 100, 105, 111, 50, 47, 111, 110, 101, 45, 112, 114, 105, 118, 97, 116, 101]) ([.bytes [100, 111, 109, 97, 105, 110], .u64Le ((Int.fdiv ((Int.ofNat i_0)) (2))), .bytes [99, 111, 109, 112, 111, 110, 101, 110, 116], .u64Le (3)]) (w_1_0) w_16_0 ∧
  0 ≤ 0 ∧
  0 < 1 ∧
  1 ≤ 1 ∧
  (25) ≠ 0 ∧
  (25) ≠ 0 ∧
  0 ≤ (Int.fmod ((Int.ofNat i_3)) (25)) ∧
  (Int.fmod ((Int.ofNat i_3)) (25)) < (1 + (Int.fmod ((Int.ofNat i_3)) (25))) ∧
  (1 + (Int.fmod ((Int.ofNat i_3)) (25))) ≤ 25 ∧
  MxxRuntime.sliceMatrix w_16_0 0 1 (Int.fmod ((Int.ofNat i_3)) (25)) (1 + (Int.fmod ((Int.ofNat i_3)) (25))) w_17_0 ∧
  0 ≤ w_4_0 ∧
  w_4_0 < 2 ∧
  2 = 2 ∧
  MxxRuntime.select w_4_0 [w_15_0, w_17_0] w_18_0 ∧
  MxxRuntime.gadgetDecomposeRuns backend 4096 25 w_18_0 w_19_0 ∧
  MxxRuntime.compactCenteredRebaseRuns 2048 w_19_0 w_20_0 ∧
  MxxRuntime.tensorRuns w_0_0 w_22_0 w_23_0

abbrev scope_805.constraints_0 (backend : MxxRuntime.BackendContext) (hashModel : MxxRuntime.HashModel) (i_0 : Nat) (i_3 : Nat) (w_1_0 : ByteArray) (w_2_0 : Int) (w_3_0 : mxxMat1) (w_4_0 : Int) (w_5_0 : mxxMat1) (w_6_0 : mxxMat3) (w_7_0 : mxxMat1) (w_8_0 : mxxMat3) (w_9_0 : mxxMat3) (w_10_0 : mxxMat4) : Prop :=
  0 ≤ ((Int.ofNat i_3)) ∧
  ((Int.ofNat i_3)) < 50 ∧
  (2) ≠ 0 ∧
  MxxRuntime.hashSample (hashModel) ([114, 110, 115, 45, 98, 103, 103, 47, 114, 111, 111, 116, 45, 105, 110, 112, 117, 116, 47, 100, 105, 111, 50, 47, 108, 97, 98, 101, 108, 45, 48]) ([.bytes [109, 101, 109, 98, 101, 114], .integer w_2_0, .bytes [100, 111, 109, 97, 105, 110], .u64Le ((Int.fdiv ((Int.ofNat i_0)) (2))), .bytes [99, 111, 109, 112, 111, 110, 101, 110, 116], .u64Le (0)]) (w_1_0) w_3_0 ∧
  (25) ≠ 0 ∧
  (2) ≠ 0 ∧
  MxxRuntime.hashSample (hashModel) ([114, 110, 115, 45, 98, 103, 103, 47, 114, 111, 111, 116, 45, 105, 110, 112, 117, 116, 47, 100, 105, 111, 50, 47, 111, 110, 101, 45, 112, 114, 105, 118, 97, 116, 101]) ([.bytes [100, 111, 109, 97, 105, 110], .u64Le ((Int.fdiv ((Int.ofNat i_0)) (2))), .bytes [99, 111, 109, 112, 111, 110, 101, 110, 116], .u64Le (0)]) (w_1_0) w_5_0 ∧
  0 ≤ 0 ∧
  0 < 1 ∧
  1 ≤ 1 ∧
  (25) ≠ 0 ∧
  (25) ≠ 0 ∧
  0 ≤ (Int.fmod ((Int.ofNat i_3)) (25)) ∧
  (Int.fmod ((Int.ofNat i_3)) (25)) < (1 + (Int.fmod ((Int.ofNat i_3)) (25))) ∧
  (1 + (Int.fmod ((Int.ofNat i_3)) (25))) ≤ 25 ∧
  MxxRuntime.sliceMatrix w_5_0 0 1 (Int.fmod ((Int.ofNat i_3)) (25)) (1 + (Int.fmod ((Int.ofNat i_3)) (25))) w_6_0 ∧
  (2) ≠ 0 ∧
  MxxRuntime.hashSample (hashModel) ([114, 110, 115, 45, 98, 103, 103, 47, 114, 111, 111, 116, 45, 105, 110, 112, 117, 116, 47, 100, 105, 111, 50, 47, 111, 110, 101, 45, 112, 114, 105, 118, 97, 116, 101]) ([.bytes [100, 111, 109, 97, 105, 110], .u64Le ((Int.fdiv ((Int.ofNat i_0)) (2))), .bytes [99, 111, 109, 112, 111, 110, 101, 110, 116], .u64Le (1)]) (w_1_0) w_7_0 ∧
  0 ≤ 0 ∧
  0 < 1 ∧
  1 ≤ 1 ∧
  (25) ≠ 0 ∧
  (25) ≠ 0 ∧
  0 ≤ (Int.fmod ((Int.ofNat i_3)) (25)) ∧
  (Int.fmod ((Int.ofNat i_3)) (25)) < (1 + (Int.fmod ((Int.ofNat i_3)) (25))) ∧
  (1 + (Int.fmod ((Int.ofNat i_3)) (25))) ≤ 25 ∧
  MxxRuntime.sliceMatrix w_7_0 0 1 (Int.fmod ((Int.ofNat i_3)) (25)) (1 + (Int.fmod ((Int.ofNat i_3)) (25))) w_8_0 ∧
  0 ≤ w_4_0 ∧
  w_4_0 < 2 ∧
  2 = 2 ∧
  MxxRuntime.select w_4_0 [w_6_0, w_8_0] w_9_0 ∧
  MxxRuntime.gadgetDecomposeRuns backend 4096 25 w_9_0 w_10_0

def scope_805 (backend : MxxRuntime.BackendContext) (hashModel : MxxRuntime.HashModel) (params : Params) (i_0 : Nat) (_ : Nat) (_ : Nat) (i_3 : Nat) (inputs : ByteArray × Int × Unit) (outputs : mxxMat2 × mxxMat2 × Unit) : Prop :=
  let _params := params
  let _backend := backend
  let w_1_0 : ByteArray := inputs.1
  let w_2_0 : Int := inputs.2.1
  let w_0_0 : mxxMat2 := (MxxRuntime.unitRow ((Int.ofNat i_3)) : mxxMat2)
  ∃ (w_3_0 : mxxMat1),
    let w_4_0 : Int := (Int.fdiv ((Int.ofNat i_3)) (25))
    ∃ (w_5_0 : mxxMat1),
      ∃ (w_6_0 : mxxMat3),
        ∃ (w_7_0 : mxxMat1),
          ∃ (w_8_0 : mxxMat3),
            ∃ (w_9_0 : mxxMat3),
              ∃ (w_10_0 : mxxMat4),
                ∃ (w_11_0 : mxxMat4),
                  let w_12_0 : mxxMat3 := MxxRuntime.matrixMul w_3_0 w_11_0
                  ∃ (w_13_0 : mxxMat1),
                    ∃ (w_14_0 : mxxMat1),
                      ∃ (w_15_0 : mxxMat3),
                        ∃ (w_16_0 : mxxMat1),
                          ∃ (w_17_0 : mxxMat3),
                            ∃ (w_18_0 : mxxMat3),
                              ∃ (w_19_0 : mxxMat4),
                                ∃ (w_20_0 : mxxMat4),
                                  let w_21_0 : mxxMat3 := MxxRuntime.matrixMul w_13_0 w_20_0
                                  let w_22_0 : mxxMat3 := MxxRuntime.matrixAdd w_12_0 w_21_0
                                  ∃ (w_23_0 : mxxMat2),
                                    ∃ (w_24_0 : mxxMat1),
                                      let w_25_0 : mxxMat3 := MxxRuntime.matrixMul w_24_0 w_11_0
                                      ∃ (w_26_0 : mxxMat1),
                                        let w_27_0 : mxxMat3 := MxxRuntime.matrixMul w_26_0 w_20_0
                                        let w_28_0 : mxxMat3 := MxxRuntime.matrixAdd w_25_0 w_27_0
                                        ∃ (w_29_0 : mxxMat2),
                                          scope_805.constraints_0 backend hashModel i_0 i_3 w_1_0 w_2_0 w_3_0 w_4_0 w_5_0 w_6_0 w_7_0 w_8_0 w_9_0 w_10_0 ∧
    scope_805.constraints_1 backend hashModel i_0 i_3 w_1_0 w_2_0 w_0_0 w_4_0 w_10_0 w_11_0 w_13_0 w_14_0 w_15_0 w_16_0 w_17_0 w_18_0 w_19_0 w_20_0 w_22_0 w_23_0 ∧
    scope_805.constraints_2 hashModel i_0 w_1_0 w_2_0 w_0_0 w_23_0 w_24_0 w_26_0 w_28_0 w_29_0 outputs

abbrev scope_1526.constraints_0 (w_1_0 : Fin 50 → mxxMat2) (w_8_0 : Fin 50 → mxxMat2) (w_4_0 : Int) (w_5_0 : mxxMat2) (w_6_0 : mxxMat2) (w_9_0 : mxxMat2) (w_10_0 : mxxMat2) (outputs : mxxMat2 × mxxMat2 × Unit) : Prop :=
  0 ≤ w_4_0 ∧
  w_4_0 < 50 ∧
  MxxRuntime.familyGetDynamic w_1_0 w_4_0 w_5_0 ∧
  0 ≤ w_4_0 ∧
  w_4_0 < 50 ∧
  MxxRuntime.familyGetDynamic w_8_0 w_4_0 w_9_0 ∧
  outputs = (w_6_0, (w_10_0, ()))

def scope_1526 (backend : MxxRuntime.BackendContext) (_ : MxxRuntime.HashModel) (params : Params) (_ : Nat) (_ : Nat) (_ : Nat) (i_3 : Nat) (inputs : mxxMat2 × mxxMat2 × (Fin 50 → mxxMat2) × (Fin 50 → mxxMat2) × Unit) (outputs : mxxMat2 × mxxMat2 × Unit) : Prop :=
  let _params := params
  let _backend := backend
  let w_0_0 : mxxMat2 := inputs.1
  let w_7_0 : mxxMat2 := inputs.2.1
  let w_1_0 : Fin 50 → mxxMat2 := inputs.2.2.1
  let w_8_0 : Fin 50 → mxxMat2 := inputs.2.2.2.1
  let w_2_0 : Int := (Int.ofNat i_3)
  let w_3_0 : Int := 2
  let w_4_0 : Int := (w_2_0 + w_3_0)
  ∃ (w_5_0 : mxxMat2),
    let w_6_0 : mxxMat2 := MxxRuntime.matrixAdd w_0_0 w_5_0
    ∃ (w_9_0 : mxxMat2),
      let w_10_0 : mxxMat2 := MxxRuntime.matrixAdd w_7_0 w_9_0
      scope_1526.constraints_0 w_1_0 w_8_0 w_4_0 w_5_0 w_6_0 w_9_0 w_10_0 outputs

abbrev scope_806.constraints_2 (backend : MxxRuntime.BackendContext) (i_3 : Nat) (w_13_0 : mxxMat1) (w_15_0 : mxxMat1) (w_0_0 : mxxMat2) (w_2_0 : Int) (w_9_0 : mxxMat4) (w_10_0 : mxxMat4) (w_14_0 : mxxMat3) (w_16_0 : mxxMat3) (w_17_0 : mxxMat3) (w_18_0 : mxxMat4) (w_19_0 : mxxMat4) (w_21_0 : mxxMat3) (w_22_0 : mxxMat2) (w_27_0 : mxxMat3) (w_28_0 : mxxMat2) (outputs : mxxMat2 × mxxMat2 × Unit) : Prop :=
  MxxRuntime.compactCenteredRebaseRuns 2048 w_9_0 w_10_0 ∧
  0 ≤ 0 ∧
  0 < 1 ∧
  1 ≤ 1 ∧
  (25) ≠ 0 ∧
  (25) ≠ 0 ∧
  0 ≤ (Int.fmod ((Int.ofNat i_3)) (25)) ∧
  (Int.fmod ((Int.ofNat i_3)) (25)) < (1 + (Int.fmod ((Int.ofNat i_3)) (25))) ∧
  (1 + (Int.fmod ((Int.ofNat i_3)) (25))) ≤ 25 ∧
  MxxRuntime.sliceMatrix w_13_0 0 1 (Int.fmod ((Int.ofNat i_3)) (25)) (1 + (Int.fmod ((Int.ofNat i_3)) (25))) w_14_0 ∧
  0 ≤ 0 ∧
  0 < 1 ∧
  1 ≤ 1 ∧
  (25) ≠ 0 ∧
  (25) ≠ 0 ∧
  0 ≤ (Int.fmod ((Int.ofNat i_3)) (25)) ∧
  (Int.fmod ((Int.ofNat i_3)) (25)) < (1 + (Int.fmod ((Int.ofNat i_3)) (25))) ∧
  (1 + (Int.fmod ((Int.ofNat i_3)) (25))) ≤ 25 ∧
  MxxRuntime.sliceMatrix w_15_0 0 1 (Int.fmod ((Int.ofNat i_3)) (25)) (1 + (Int.fmod ((Int.ofNat i_3)) (25))) w_16_0 ∧
  0 ≤ w_2_0 ∧
  w_2_0 < 2 ∧
  2 = 2 ∧
  MxxRuntime.select w_2_0 [w_14_0, w_16_0] w_17_0 ∧
  MxxRuntime.gadgetDecomposeRuns backend 4096 25 w_17_0 w_18_0 ∧
  MxxRuntime.compactCenteredRebaseRuns 2048 w_18_0 w_19_0 ∧
  MxxRuntime.tensorRuns w_0_0 w_21_0 w_22_0 ∧
  MxxRuntime.tensorRuns w_0_0 w_27_0 w_28_0 ∧
  outputs = (w_22_0, (w_28_0, ()))

abbrev scope_806.constraints_1 (backend : MxxRuntime.BackendContext) (hashModel : MxxRuntime.HashModel) (i_0 : Nat) (i_1 : Nat) (i_2 : Nat) (i_3 : Nat) (w_3_0 : ByteArray) (w_2_0 : Int) (w_5_0 : mxxMat3) (w_6_0 : mxxMat1) (w_7_0 : mxxMat3) (w_8_0 : mxxMat3) (w_9_0 : mxxMat4) : Prop :=
  (1100) ≠ 0 ∧
  (5) ≠ 0 ∧
  (25) ≠ 0 ∧
  (1100) ≠ 0 ∧
  (5) ≠ 0 ∧
  (25) ≠ 0 ∧
  (8800) ≠ 0 ∧
  (1100) ≠ 0 ∧
  (1100) ≠ 0 ∧
  (5) ≠ 0 ∧
  (25) ≠ 0 ∧
  (1100) ≠ 0 ∧
  (5) ≠ 0 ∧
  (25) ≠ 0 ∧
  (8800) ≠ 0 ∧
  (2) ≠ 0 ∧
  (2) ≠ 0 ∧
  MxxRuntime.hashSample (hashModel) ([114, 110, 115, 45, 98, 103, 103, 47, 114, 104, 115, 47, 82, 104, 115, 73, 100, 40, 51, 41, 47, 48, 47, 49]) ([.bytes [112, 97, 114, 97, 109, 101, 116, 101, 114, 115], .decimal (mxxNat4), .bytes [112, 114, 111, 103, 114, 97, 109], .decimal (mxxNat6), .bytes [109, 101, 109, 98, 101, 114], .integer ((((1 + (Int.ofNat i_2)) + (2 * (Int.fdiv ((((1000 * (Int.fdiv (8800) (1100))) + ((25 * (Int.fdiv (8800) (1100))) * (Int.fdiv ((Int.fdiv ((Int.ofNat i_1)) (5))) (25)))) + ((Int.fdiv (8800) (1100)) * (Int.fmod ((Int.fdiv ((Int.ofNat i_1)) (5))) (25))))) (8800)))) + (2 * (Int.fmod ((((1000 * (Int.fdiv (8800) (1100))) + ((25 * (Int.fdiv (8800) (1100))) * (Int.fdiv ((Int.fdiv ((Int.ofNat i_1)) (5))) (25)))) + ((Int.fdiv (8800) (1100)) * (Int.fmod ((Int.fdiv ((Int.ofNat i_1)) (5))) (25))))) (8800))))), .bytes [100, 111, 109, 97, 105, 110], .u64Le ((Int.fdiv ((Int.ofNat i_0)) (2))), .u64Le ((Int.fmod ((Int.ofNat i_0)) (2))), .bytes [99, 111, 109, 112, 111, 110, 101, 110, 116], .u64Le (1)]) (w_3_0) w_6_0 ∧
  0 ≤ 0 ∧
  0 < 1 ∧
  1 ≤ 1 ∧
  (25) ≠ 0 ∧
  (25) ≠ 0 ∧
  0 ≤ (Int.fmod ((Int.ofNat i_3)) (25)) ∧
  (Int.fmod ((Int.ofNat i_3)) (25)) < (1 + (Int.fmod ((Int.ofNat i_3)) (25))) ∧
  (1 + (Int.fmod ((Int.ofNat i_3)) (25))) ≤ 25 ∧
  MxxRuntime.sliceMatrix w_6_0 0 1 (Int.fmod ((Int.ofNat i_3)) (25)) (1 + (Int.fmod ((Int.ofNat i_3)) (25))) w_7_0 ∧
  0 ≤ w_2_0 ∧
  w_2_0 < 2 ∧
  2 = 2 ∧
  MxxRuntime.select w_2_0 [w_5_0, w_7_0] w_8_0 ∧
  MxxRuntime.gadgetDecomposeRuns backend 4096 25 w_8_0 w_9_0

abbrev scope_806.constraints_0 (hashModel : MxxRuntime.HashModel) (i_0 : Nat) (i_1 : Nat) (i_2 : Nat) (i_3 : Nat) (w_3_0 : ByteArray) (w_4_0 : mxxMat1) (w_5_0 : mxxMat3) : Prop :=
  0 ≤ ((Int.ofNat i_3)) ∧
  ((Int.ofNat i_3)) < 50 ∧
  (25) ≠ 0 ∧
  (1100) ≠ 0 ∧
  (1100) ≠ 0 ∧
  (5) ≠ 0 ∧
  (25) ≠ 0 ∧
  (1100) ≠ 0 ∧
  (5) ≠ 0 ∧
  (25) ≠ 0 ∧
  (8800) ≠ 0 ∧
  (1100) ≠ 0 ∧
  (1100) ≠ 0 ∧
  (5) ≠ 0 ∧
  (25) ≠ 0 ∧
  (1100) ≠ 0 ∧
  (5) ≠ 0 ∧
  (25) ≠ 0 ∧
  (8800) ≠ 0 ∧
  (2) ≠ 0 ∧
  (2) ≠ 0 ∧
  MxxRuntime.hashSample (hashModel) ([114, 110, 115, 45, 98, 103, 103, 47, 114, 104, 115, 47, 82, 104, 115, 73, 100, 40, 51, 41, 47, 48, 47, 49]) ([.bytes [112, 97, 114, 97, 109, 101, 116, 101, 114, 115], .decimal (mxxNat4), .bytes [112, 114, 111, 103, 114, 97, 109], .decimal (mxxNat6), .bytes [109, 101, 109, 98, 101, 114], .integer ((((1 + (Int.ofNat i_2)) + (2 * (Int.fdiv ((((1000 * (Int.fdiv (8800) (1100))) + ((25 * (Int.fdiv (8800) (1100))) * (Int.fdiv ((Int.fdiv ((Int.ofNat i_1)) (5))) (25)))) + ((Int.fdiv (8800) (1100)) * (Int.fmod ((Int.fdiv ((Int.ofNat i_1)) (5))) (25))))) (8800)))) + (2 * (Int.fmod ((((1000 * (Int.fdiv (8800) (1100))) + ((25 * (Int.fdiv (8800) (1100))) * (Int.fdiv ((Int.fdiv ((Int.ofNat i_1)) (5))) (25)))) + ((Int.fdiv (8800) (1100)) * (Int.fmod ((Int.fdiv ((Int.ofNat i_1)) (5))) (25))))) (8800))))), .bytes [100, 111, 109, 97, 105, 110], .u64Le ((Int.fdiv ((Int.ofNat i_0)) (2))), .u64Le ((Int.fmod ((Int.ofNat i_0)) (2))), .bytes [99, 111, 109, 112, 111, 110, 101, 110, 116], .u64Le (0)]) (w_3_0) w_4_0 ∧
  0 ≤ 0 ∧
  0 < 1 ∧
  1 ≤ 1 ∧
  (25) ≠ 0 ∧
  (25) ≠ 0 ∧
  0 ≤ (Int.fmod ((Int.ofNat i_3)) (25)) ∧
  (Int.fmod ((Int.ofNat i_3)) (25)) < (1 + (Int.fmod ((Int.ofNat i_3)) (25))) ∧
  (1 + (Int.fmod ((Int.ofNat i_3)) (25))) ≤ 25 ∧
  MxxRuntime.sliceMatrix w_4_0 0 1 (Int.fmod ((Int.ofNat i_3)) (25)) (1 + (Int.fmod ((Int.ofNat i_3)) (25))) w_5_0 ∧
  (1100) ≠ 0

def scope_806 (backend : MxxRuntime.BackendContext) (hashModel : MxxRuntime.HashModel) (params : Params) (i_0 : Nat) (i_1 : Nat) (i_2 : Nat) (i_3 : Nat) (inputs : mxxMat1 × ByteArray × mxxMat1 × mxxMat1 × mxxMat1 × mxxMat1 × mxxMat1 × Unit) (outputs : mxxMat2 × mxxMat2 × Unit) : Prop :=
  let _params := params
  let _backend := backend
  let w_1_0 : mxxMat1 := inputs.1
  let w_3_0 : ByteArray := inputs.2.1
  let w_12_0 : mxxMat1 := inputs.2.2.1
  let w_13_0 : mxxMat1 := inputs.2.2.2.1
  let w_15_0 : mxxMat1 := inputs.2.2.2.2.1
  let w_23_0 : mxxMat1 := inputs.2.2.2.2.2.1
  let w_25_0 : mxxMat1 := inputs.2.2.2.2.2.2.1
  let w_0_0 : mxxMat2 := (MxxRuntime.unitRow ((Int.ofNat i_3)) : mxxMat2)
  let w_2_0 : Int := (Int.fdiv ((Int.ofNat i_3)) (25))
  ∃ (w_4_0 : mxxMat1),
    ∃ (w_5_0 : mxxMat3),
      ∃ (w_6_0 : mxxMat1),
        ∃ (w_7_0 : mxxMat3),
          ∃ (w_8_0 : mxxMat3),
            ∃ (w_9_0 : mxxMat4),
              ∃ (w_10_0 : mxxMat4),
                let w_11_0 : mxxMat3 := MxxRuntime.matrixMul w_1_0 w_10_0
                ∃ (w_14_0 : mxxMat3),
                  ∃ (w_16_0 : mxxMat3),
                    ∃ (w_17_0 : mxxMat3),
                      ∃ (w_18_0 : mxxMat4),
                        ∃ (w_19_0 : mxxMat4),
                          let w_20_0 : mxxMat3 := MxxRuntime.matrixMul w_12_0 w_19_0
                          let w_21_0 : mxxMat3 := MxxRuntime.matrixAdd w_11_0 w_20_0
                          ∃ (w_22_0 : mxxMat2),
                            let w_24_0 : mxxMat3 := MxxRuntime.matrixMul w_23_0 w_10_0
                            let w_26_0 : mxxMat3 := MxxRuntime.matrixMul w_25_0 w_19_0
                            let w_27_0 : mxxMat3 := MxxRuntime.matrixAdd w_24_0 w_26_0
                            ∃ (w_28_0 : mxxMat2),
                              scope_806.constraints_0 hashModel i_0 i_1 i_2 i_3 w_3_0 w_4_0 w_5_0 ∧
    scope_806.constraints_1 backend hashModel i_0 i_1 i_2 i_3 w_3_0 w_2_0 w_5_0 w_6_0 w_7_0 w_8_0 w_9_0 ∧
    scope_806.constraints_2 backend i_3 w_13_0 w_15_0 w_0_0 w_2_0 w_9_0 w_10_0 w_14_0 w_16_0 w_17_0 w_18_0 w_19_0 w_21_0 w_22_0 w_27_0 w_28_0 outputs

abbrev scope_1527.constraints_0 (w_1_0 : Fin 50 → mxxMat2) (w_8_0 : Fin 50 → mxxMat2) (w_4_0 : Int) (w_5_0 : mxxMat2) (w_6_0 : mxxMat2) (w_9_0 : mxxMat2) (w_10_0 : mxxMat2) (outputs : mxxMat2 × mxxMat2 × Unit) : Prop :=
  0 ≤ w_4_0 ∧
  w_4_0 < 50 ∧
  MxxRuntime.familyGetDynamic w_1_0 w_4_0 w_5_0 ∧
  0 ≤ w_4_0 ∧
  w_4_0 < 50 ∧
  MxxRuntime.familyGetDynamic w_8_0 w_4_0 w_9_0 ∧
  outputs = (w_6_0, (w_10_0, ()))

def scope_1527 (backend : MxxRuntime.BackendContext) (_ : MxxRuntime.HashModel) (params : Params) (_ : Nat) (_ : Nat) (_ : Nat) (i_3 : Nat) (inputs : mxxMat2 × mxxMat2 × (Fin 50 → mxxMat2) × (Fin 50 → mxxMat2) × Unit) (outputs : mxxMat2 × mxxMat2 × Unit) : Prop :=
  let _params := params
  let _backend := backend
  let w_0_0 : mxxMat2 := inputs.1
  let w_7_0 : mxxMat2 := inputs.2.1
  let w_1_0 : Fin 50 → mxxMat2 := inputs.2.2.1
  let w_8_0 : Fin 50 → mxxMat2 := inputs.2.2.2.1
  let w_2_0 : Int := (Int.ofNat i_3)
  let w_3_0 : Int := 2
  let w_4_0 : Int := (w_2_0 + w_3_0)
  ∃ (w_5_0 : mxxMat2),
    let w_6_0 : mxxMat2 := MxxRuntime.matrixAdd w_0_0 w_5_0
    ∃ (w_9_0 : mxxMat2),
      let w_10_0 : mxxMat2 := MxxRuntime.matrixAdd w_7_0 w_9_0
      scope_1527.constraints_0 w_1_0 w_8_0 w_4_0 w_5_0 w_6_0 w_9_0 w_10_0 outputs

set_option genInjectivity false in
set_option genSizeOf false in
structure scope_1302.Witness where
  w_6_0 : Int
  w_7_0 : Fin 50 → mxxMat2
  w_7_1 : Fin 50 → mxxMat2
  w_8_0 : mxxMat2
  w_9_0 : mxxMat2
  w_11_0 : mxxMat2
  w_12_0 : mxxMat2
  w_14_0 : mxxMat2
  w_14_1 : mxxMat2
  w_15_0 : mxxMat1
  w_17_0 : mxxMat1
  w_20_0 : mxxMat1
  w_22_0 : mxxMat1
  w_23_0 : mxxMat1
  w_24_0 : mxxMat1
  w_25_0 : Fin 50 → mxxMat2
  w_25_1 : Fin 50 → mxxMat2
  w_26_0 : mxxMat2
  w_27_0 : mxxMat2
  w_29_0 : mxxMat2
  w_30_0 : mxxMat2
  w_32_0 : mxxMat2
  w_32_1 : mxxMat2
  w_33_0 : mxxMat1
  w_36_0 : mxxMat1
  w_39_0 : mxxMat1
  w_42_0 : mxxMat1

abbrev scope_1302.constraints_3 (w_32_0 : mxxMat2) (w_32_1 : mxxMat2) (w_34_0 : mxxMat1) (w_36_0 : mxxMat1) (w_37_0 : mxxMat1) (w_39_0 : mxxMat1) (w_40_0 : mxxMat1) (w_42_0 : mxxMat1) (w_43_0 : mxxMat1) (outputs : mxxMat1 × mxxMat1 × mxxMat1 × mxxMat1 × Unit) : Prop :=
  25 < 50 ∧
  50 ≤ 50 ∧
  MxxRuntime.sliceMatrix w_32_0 0 1 25 50 w_36_0 ∧
  0 ≤ 0 ∧
  0 < 1 ∧
  1 ≤ 1 ∧
  0 ≤ 0 ∧
  0 < 25 ∧
  25 ≤ 50 ∧
  MxxRuntime.sliceMatrix w_32_1 0 1 0 25 w_39_0 ∧
  0 ≤ 0 ∧
  0 < 1 ∧
  1 ≤ 1 ∧
  0 ≤ 25 ∧
  25 < 50 ∧
  50 ≤ 50 ∧
  MxxRuntime.sliceMatrix w_32_1 0 1 25 50 w_42_0 ∧
  outputs = (w_34_0, (w_37_0, (w_40_0, (w_43_0, ()))))

abbrev scope_1302.constraints_2 (backend : MxxRuntime.BackendContext) (hashModel : MxxRuntime.HashModel) (params : Params) (i_0 : Nat) (i_1 : Nat) (i_2 : Nat) (w_16_0 : ByteArray) (w_14_1 : mxxMat2) (w_15_0 : mxxMat1) (w_17_0 : mxxMat1) (w_20_0 : mxxMat1) (w_22_0 : mxxMat1) (w_23_0 : mxxMat1) (w_24_0 : mxxMat1) (w_25_0 : Fin 50 → mxxMat2) (w_25_1 : Fin 50 → mxxMat2) (w_26_0 : mxxMat2) (w_27_0 : mxxMat2) (w_28_0 : mxxMat2) (w_29_0 : mxxMat2) (w_30_0 : mxxMat2) (w_31_0 : mxxMat2) (w_32_0 : mxxMat2) (w_32_1 : mxxMat2) (w_33_0 : mxxMat1) : Prop :=
  0 < 1 ∧
  1 ≤ 1 ∧
  0 ≤ 0 ∧
  0 < 25 ∧
  25 ≤ 50 ∧
  MxxRuntime.sliceMatrix w_14_1 0 1 0 25 w_23_0 ∧
  0 ≤ 0 ∧
  0 < 1 ∧
  1 ≤ 1 ∧
  0 ≤ 25 ∧
  25 < 50 ∧
  50 ≤ 50 ∧
  MxxRuntime.sliceMatrix w_14_1 0 1 25 50 w_24_0 ∧
  (50) = 50 ∧
  (∀ i : Fin 50, scope_806 backend hashModel params i_0 i_1 i_2 i (w_15_0, (w_16_0, (w_17_0, (w_20_0, (w_22_0, (w_23_0, (w_24_0, ()))))))) ((w_25_0 i), ((w_25_1 i), ()))) ∧
  MxxRuntime.familyGetStatic w_25_0 (0) w_26_0 ∧
  MxxRuntime.familyGetStatic w_25_0 (1) w_27_0 ∧
  MxxRuntime.familyGetStatic w_25_1 (0) w_29_0 ∧
  MxxRuntime.familyGetStatic w_25_1 (1) w_30_0 ∧
  0 ≤ (48) ∧
  MxxIR.IterRuns (fun (i : Nat) (current next : mxxMat2 × mxxMat2 × Unit) => scope_1527 backend hashModel params i_0 i_1 i_2 i (current.1, (current.2.1, (w_25_0, (w_25_1, ())))) next) (Int.toNat (48)) (w_28_0, (w_31_0, ())) (w_32_0, (w_32_1, ())) ∧
  0 ≤ 0 ∧
  0 < 1 ∧
  1 ≤ 1 ∧
  0 ≤ 0 ∧
  0 < 25 ∧
  25 ≤ 50 ∧
  MxxRuntime.sliceMatrix w_32_0 0 1 0 25 w_33_0 ∧
  0 ≤ 0 ∧
  0 < 1 ∧
  1 ≤ 1 ∧
  0 ≤ 25

abbrev scope_1302.constraints_1 (w_18_0 : Fin 17600 → mxxMat1) (w_21_0 : Fin 17600 → mxxMat1) (w_14_0 : mxxMat2) (w_15_0 : mxxMat1) (w_17_0 : mxxMat1) (w_19_0 : Int) (w_20_0 : mxxMat1) (w_22_0 : mxxMat1) : Prop :=
  25 ≤ 50 ∧
  MxxRuntime.sliceMatrix w_14_0 0 1 0 25 w_15_0 ∧
  0 ≤ 0 ∧
  0 < 1 ∧
  1 ≤ 1 ∧
  0 ≤ 25 ∧
  25 < 50 ∧
  50 ≤ 50 ∧
  MxxRuntime.sliceMatrix w_14_0 0 1 25 50 w_17_0 ∧
  (1100) ≠ 0 ∧
  (1100) ≠ 0 ∧
  (5) ≠ 0 ∧
  (25) ≠ 0 ∧
  (1100) ≠ 0 ∧
  (5) ≠ 0 ∧
  (25) ≠ 0 ∧
  (8800) ≠ 0 ∧
  (1100) ≠ 0 ∧
  (1100) ≠ 0 ∧
  (5) ≠ 0 ∧
  (25) ≠ 0 ∧
  (1100) ≠ 0 ∧
  (5) ≠ 0 ∧
  (25) ≠ 0 ∧
  (8800) ≠ 0 ∧
  0 ≤ w_19_0 ∧
  w_19_0 < 17600 ∧
  MxxRuntime.familyGetDynamic w_18_0 w_19_0 w_20_0 ∧
  0 ≤ w_19_0 ∧
  w_19_0 < 17600 ∧
  MxxRuntime.familyGetDynamic w_21_0 w_19_0 w_22_0 ∧
  0 ≤ 0

abbrev scope_1302.constraints_0 (backend : MxxRuntime.BackendContext) (hashModel : MxxRuntime.HashModel) (params : Params) (i_0 : Nat) (i_1 : Nat) (i_2 : Nat) (w_1_0 : ByteArray) (w_2_0 : Fin 35200 → Int) (w_5_0 : Int) (w_6_0 : Int) (w_7_0 : Fin 50 → mxxMat2) (w_7_1 : Fin 50 → mxxMat2) (w_8_0 : mxxMat2) (w_9_0 : mxxMat2) (w_10_0 : mxxMat2) (w_11_0 : mxxMat2) (w_12_0 : mxxMat2) (w_13_0 : mxxMat2) (w_14_0 : mxxMat2) (w_14_1 : mxxMat2) : Prop :=
  (1100) ≠ 0 ∧
  (1100) ≠ 0 ∧
  (5) ≠ 0 ∧
  (25) ≠ 0 ∧
  (1100) ≠ 0 ∧
  (5) ≠ 0 ∧
  (25) ≠ 0 ∧
  (8800) ≠ 0 ∧
  (1100) ≠ 0 ∧
  (1100) ≠ 0 ∧
  (5) ≠ 0 ∧
  (25) ≠ 0 ∧
  (1100) ≠ 0 ∧
  (5) ≠ 0 ∧
  (25) ≠ 0 ∧
  (8800) ≠ 0 ∧
  0 ≤ w_5_0 ∧
  w_5_0 < 35200 ∧
  MxxRuntime.familyGetDynamic w_2_0 w_5_0 w_6_0 ∧
  (50) = 50 ∧
  (∀ i : Fin 50, scope_805 backend hashModel params i_0 i_1 i_2 i (w_1_0, (w_6_0, ())) ((w_7_0 i), ((w_7_1 i), ()))) ∧
  MxxRuntime.familyGetStatic w_7_0 (0) w_8_0 ∧
  MxxRuntime.familyGetStatic w_7_0 (1) w_9_0 ∧
  MxxRuntime.familyGetStatic w_7_1 (0) w_11_0 ∧
  MxxRuntime.familyGetStatic w_7_1 (1) w_12_0 ∧
  0 ≤ (48) ∧
  MxxIR.IterRuns (fun (i : Nat) (current next : mxxMat2 × mxxMat2 × Unit) => scope_1526 backend hashModel params i_0 i_1 i_2 i (current.1, (current.2.1, (w_7_0, (w_7_1, ())))) next) (Int.toNat (48)) (w_10_0, (w_13_0, ())) (w_14_0, (w_14_1, ())) ∧
  0 ≤ 0 ∧
  0 < 1 ∧
  1 ≤ 1 ∧
  0 ≤ 0 ∧
  0 < 25

abbrev scope_1302.body (backend : MxxRuntime.BackendContext) (hashModel : MxxRuntime.HashModel) (params : Params) (i_0 : Nat) (i_1 : Nat) (i_2 : Nat) (inputs : mxxMat1 × mxxMat1 × mxxMat1 × mxxMat1 × ByteArray × (Fin 35200 → Int) × Int × ByteArray × (Fin 17600 → mxxMat1) × (Fin 17600 → mxxMat1) × Unit) (outputs : mxxMat1 × mxxMat1 × mxxMat1 × mxxMat1 × Unit) (witness : scope_1302.Witness) : Prop :=
  let _params := params
  let _backend := backend
  let w_0_0 : mxxMat1 := inputs.1
  let w_35_0 : mxxMat1 := inputs.2.1
  let w_38_0 : mxxMat1 := inputs.2.2.1
  let w_41_0 : mxxMat1 := inputs.2.2.2.1
  let w_1_0 : ByteArray := inputs.2.2.2.2.1
  let w_2_0 : Fin 35200 → Int := inputs.2.2.2.2.2.1
  let w_3_0 : Int := inputs.2.2.2.2.2.2.1
  let w_16_0 : ByteArray := inputs.2.2.2.2.2.2.2.1
  let w_18_0 : Fin 17600 → mxxMat1 := inputs.2.2.2.2.2.2.2.2.1
  let w_21_0 : Fin 17600 → mxxMat1 := inputs.2.2.2.2.2.2.2.2.2.1
  let w_4_0 : Int := (((1 + (Int.ofNat i_2)) + (2 * (Int.fdiv ((((1000 * (Int.fdiv (8800) (1100))) + ((25 * (Int.fdiv (8800) (1100))) * (Int.fdiv ((Int.fdiv ((Int.ofNat i_1)) (5))) (25)))) + ((Int.fdiv (8800) (1100)) * (Int.fmod ((Int.fdiv ((Int.ofNat i_1)) (5))) (25))))) (8800)))) + (2 * (Int.fmod ((((1000 * (Int.fdiv (8800) (1100))) + ((25 * (Int.fdiv (8800) (1100))) * (Int.fdiv ((Int.fdiv ((Int.ofNat i_1)) (5))) (25)))) + ((Int.fdiv (8800) (1100)) * (Int.fmod ((Int.fdiv ((Int.ofNat i_1)) (5))) (25))))) (8800))))
  let w_5_0 : Int := (w_3_0 + w_4_0)
  let w_6_0 := witness.w_6_0
  let w_7_0 := witness.w_7_0
  let w_7_1 := witness.w_7_1
  let w_8_0 := witness.w_8_0
  let w_9_0 := witness.w_9_0
  let w_10_0 : mxxMat2 := MxxRuntime.matrixAdd w_8_0 w_9_0
  let w_11_0 := witness.w_11_0
  let w_12_0 := witness.w_12_0
  let w_13_0 : mxxMat2 := MxxRuntime.matrixAdd w_11_0 w_12_0
  let w_14_0 := witness.w_14_0
  let w_14_1 := witness.w_14_1
  let w_15_0 := witness.w_15_0
  let w_17_0 := witness.w_17_0
  let w_19_0 : Int := (((1 + (Int.ofNat i_2)) + (2 * (Int.fdiv ((((1000 * (Int.fdiv (8800) (1100))) + ((25 * (Int.fdiv (8800) (1100))) * (Int.fdiv ((Int.fdiv ((Int.ofNat i_1)) (5))) (25)))) + ((Int.fdiv (8800) (1100)) * (Int.fmod ((Int.fdiv ((Int.ofNat i_1)) (5))) (25))))) (8800)))) + (2 * (Int.fmod ((((1000 * (Int.fdiv (8800) (1100))) + ((25 * (Int.fdiv (8800) (1100))) * (Int.fdiv ((Int.fdiv ((Int.ofNat i_1)) (5))) (25)))) + ((Int.fdiv (8800) (1100)) * (Int.fmod ((Int.fdiv ((Int.ofNat i_1)) (5))) (25))))) (8800))))
  let w_20_0 := witness.w_20_0
  let w_22_0 := witness.w_22_0
  let w_23_0 := witness.w_23_0
  let w_24_0 := witness.w_24_0
  let w_25_0 := witness.w_25_0
  let w_25_1 := witness.w_25_1
  let w_26_0 := witness.w_26_0
  let w_27_0 := witness.w_27_0
  let w_28_0 : mxxMat2 := MxxRuntime.matrixAdd w_26_0 w_27_0
  let w_29_0 := witness.w_29_0
  let w_30_0 := witness.w_30_0
  let w_31_0 : mxxMat2 := MxxRuntime.matrixAdd w_29_0 w_30_0
  let w_32_0 := witness.w_32_0
  let w_32_1 := witness.w_32_1
  let w_33_0 := witness.w_33_0
  let w_34_0 : mxxMat1 := MxxRuntime.matrixAdd w_0_0 w_33_0
  let w_36_0 := witness.w_36_0
  let w_37_0 : mxxMat1 := MxxRuntime.matrixAdd w_35_0 w_36_0
  let w_39_0 := witness.w_39_0
  let w_40_0 : mxxMat1 := MxxRuntime.matrixAdd w_38_0 w_39_0
  let w_42_0 := witness.w_42_0
  let w_43_0 : mxxMat1 := MxxRuntime.matrixAdd w_41_0 w_42_0
  scope_1302.constraints_0 backend hashModel params i_0 i_1 i_2 w_1_0 w_2_0 w_5_0 w_6_0 w_7_0 w_7_1 w_8_0 w_9_0 w_10_0 w_11_0 w_12_0 w_13_0 w_14_0 w_14_1 ∧
    scope_1302.constraints_1 w_18_0 w_21_0 w_14_0 w_15_0 w_17_0 w_19_0 w_20_0 w_22_0 ∧
    scope_1302.constraints_2 backend hashModel params i_0 i_1 i_2 w_16_0 w_14_1 w_15_0 w_17_0 w_20_0 w_22_0 w_23_0 w_24_0 w_25_0 w_25_1 w_26_0 w_27_0 w_28_0 w_29_0 w_30_0 w_31_0 w_32_0 w_32_1 w_33_0 ∧
    scope_1302.constraints_3 w_32_0 w_32_1 w_34_0 w_36_0 w_37_0 w_39_0 w_40_0 w_42_0 w_43_0 outputs

def scope_1302 (backend : MxxRuntime.BackendContext) (hashModel : MxxRuntime.HashModel) (params : Params) (i_0 : Nat) (i_1 : Nat) (i_2 : Nat) (inputs : mxxMat1 × mxxMat1 × mxxMat1 × mxxMat1 × ByteArray × (Fin 35200 → Int) × Int × ByteArray × (Fin 17600 → mxxMat1) × (Fin 17600 → mxxMat1) × Unit) (outputs : mxxMat1 × mxxMat1 × mxxMat1 × mxxMat1 × Unit) : Prop :=
  ∃ witness : scope_1302.Witness,
    scope_1302.body backend hashModel params i_0 i_1 i_2 inputs outputs witness

abbrev scope_639.constraints_1 (backend : MxxRuntime.BackendContext) (hashModel : MxxRuntime.HashModel) (i_0 : Nat) (i_2 : Nat) (w_1_0 : ByteArray) (w_2_0 : Int) (w_14_0 : mxxMat1) (w_16_0 : mxxMat1) (w_0_0 : mxxMat2) (w_4_0 : Int) (w_15_0 : mxxMat3) (w_17_0 : mxxMat3) (w_18_0 : mxxMat3) (w_19_0 : mxxMat4) (w_20_0 : mxxMat4) (w_22_0 : mxxMat3) (w_23_0 : mxxMat2) (w_24_0 : mxxMat1) (w_26_0 : mxxMat1) (w_28_0 : mxxMat3) (w_29_0 : mxxMat2) (outputs : mxxMat2 × mxxMat2 × Unit) : Prop :=
  0 < 1 ∧
  1 ≤ 1 ∧
  (25) ≠ 0 ∧
  (25) ≠ 0 ∧
  0 ≤ (Int.fmod ((Int.ofNat i_2)) (25)) ∧
  (Int.fmod ((Int.ofNat i_2)) (25)) < (1 + (Int.fmod ((Int.ofNat i_2)) (25))) ∧
  (1 + (Int.fmod ((Int.ofNat i_2)) (25))) ≤ 25 ∧
  MxxRuntime.sliceMatrix w_14_0 0 1 (Int.fmod ((Int.ofNat i_2)) (25)) (1 + (Int.fmod ((Int.ofNat i_2)) (25))) w_15_0 ∧
  0 ≤ 0 ∧
  0 < 1 ∧
  1 ≤ 1 ∧
  (25) ≠ 0 ∧
  (25) ≠ 0 ∧
  0 ≤ (Int.fmod ((Int.ofNat i_2)) (25)) ∧
  (Int.fmod ((Int.ofNat i_2)) (25)) < (1 + (Int.fmod ((Int.ofNat i_2)) (25))) ∧
  (1 + (Int.fmod ((Int.ofNat i_2)) (25))) ≤ 25 ∧
  MxxRuntime.sliceMatrix w_16_0 0 1 (Int.fmod ((Int.ofNat i_2)) (25)) (1 + (Int.fmod ((Int.ofNat i_2)) (25))) w_17_0 ∧
  0 ≤ w_4_0 ∧
  w_4_0 < 2 ∧
  2 = 2 ∧
  MxxRuntime.select w_4_0 [w_15_0, w_17_0] w_18_0 ∧
  MxxRuntime.gadgetDecomposeRuns backend 4096 25 w_18_0 w_19_0 ∧
  MxxRuntime.compactCenteredRebaseRuns 2048 w_19_0 w_20_0 ∧
  MxxRuntime.tensorRuns w_0_0 w_22_0 w_23_0 ∧
  (2) ≠ 0 ∧
  MxxRuntime.hashSample (hashModel) ([114, 110, 115, 45, 98, 103, 103, 47, 114, 111, 111, 116, 45, 105, 110, 112, 117, 116, 47, 100, 105, 111, 50, 47, 108, 97, 98, 101, 108, 45, 48]) ([.bytes [109, 101, 109, 98, 101, 114], .integer w_2_0, .bytes [100, 111, 109, 97, 105, 110], .u64Le ((Int.fdiv ((Int.ofNat i_0)) (2))), .bytes [99, 111, 109, 112, 111, 110, 101, 110, 116], .u64Le (2)]) (w_1_0) w_24_0 ∧
  (2) ≠ 0 ∧
  MxxRuntime.hashSample (hashModel) ([114, 110, 115, 45, 98, 103, 103, 47, 114, 111, 111, 116, 45, 105, 110, 112, 117, 116, 47, 100, 105, 111, 50, 47, 108, 97, 98, 101, 108, 45, 48]) ([.bytes [109, 101, 109, 98, 101, 114], .integer w_2_0, .bytes [100, 111, 109, 97, 105, 110], .u64Le ((Int.fdiv ((Int.ofNat i_0)) (2))), .bytes [99, 111, 109, 112, 111, 110, 101, 110, 116], .u64Le (3)]) (w_1_0) w_26_0 ∧
  MxxRuntime.tensorRuns w_0_0 w_28_0 w_29_0 ∧
  outputs = (w_23_0, (w_29_0, ()))

abbrev scope_639.constraints_0 (backend : MxxRuntime.BackendContext) (hashModel : MxxRuntime.HashModel) (i_0 : Nat) (i_2 : Nat) (w_1_0 : ByteArray) (w_2_0 : Int) (w_5_0 : mxxMat1) (w_7_0 : mxxMat1) (w_3_0 : mxxMat1) (w_4_0 : Int) (w_6_0 : mxxMat3) (w_8_0 : mxxMat3) (w_9_0 : mxxMat3) (w_10_0 : mxxMat4) (w_11_0 : mxxMat4) (w_13_0 : mxxMat1) : Prop :=
  0 ≤ ((Int.ofNat i_2)) ∧
  ((Int.ofNat i_2)) < 50 ∧
  (2) ≠ 0 ∧
  MxxRuntime.hashSample (hashModel) ([114, 110, 115, 45, 98, 103, 103, 47, 114, 111, 111, 116, 45, 105, 110, 112, 117, 116, 47, 100, 105, 111, 50, 47, 108, 97, 98, 101, 108, 45, 48]) ([.bytes [109, 101, 109, 98, 101, 114], .integer w_2_0, .bytes [100, 111, 109, 97, 105, 110], .u64Le ((Int.fdiv ((Int.ofNat i_0)) (2))), .bytes [99, 111, 109, 112, 111, 110, 101, 110, 116], .u64Le (0)]) (w_1_0) w_3_0 ∧
  (25) ≠ 0 ∧
  0 ≤ 0 ∧
  0 < 1 ∧
  1 ≤ 1 ∧
  (25) ≠ 0 ∧
  (25) ≠ 0 ∧
  0 ≤ (Int.fmod ((Int.ofNat i_2)) (25)) ∧
  (Int.fmod ((Int.ofNat i_2)) (25)) < (1 + (Int.fmod ((Int.ofNat i_2)) (25))) ∧
  (1 + (Int.fmod ((Int.ofNat i_2)) (25))) ≤ 25 ∧
  MxxRuntime.sliceMatrix w_5_0 0 1 (Int.fmod ((Int.ofNat i_2)) (25)) (1 + (Int.fmod ((Int.ofNat i_2)) (25))) w_6_0 ∧
  0 ≤ 0 ∧
  0 < 1 ∧
  1 ≤ 1 ∧
  (25) ≠ 0 ∧
  (25) ≠ 0 ∧
  0 ≤ (Int.fmod ((Int.ofNat i_2)) (25)) ∧
  (Int.fmod ((Int.ofNat i_2)) (25)) < (1 + (Int.fmod ((Int.ofNat i_2)) (25))) ∧
  (1 + (Int.fmod ((Int.ofNat i_2)) (25))) ≤ 25 ∧
  MxxRuntime.sliceMatrix w_7_0 0 1 (Int.fmod ((Int.ofNat i_2)) (25)) (1 + (Int.fmod ((Int.ofNat i_2)) (25))) w_8_0 ∧
  0 ≤ w_4_0 ∧
  w_4_0 < 2 ∧
  2 = 2 ∧
  MxxRuntime.select w_4_0 [w_6_0, w_8_0] w_9_0 ∧
  MxxRuntime.gadgetDecomposeRuns backend 4096 25 w_9_0 w_10_0 ∧
  MxxRuntime.compactCenteredRebaseRuns 2048 w_10_0 w_11_0 ∧
  (2) ≠ 0 ∧
  MxxRuntime.hashSample (hashModel) ([114, 110, 115, 45, 98, 103, 103, 47, 114, 111, 111, 116, 45, 105, 110, 112, 117, 116, 47, 100, 105, 111, 50, 47, 108, 97, 98, 101, 108, 45, 48]) ([.bytes [109, 101, 109, 98, 101, 114], .integer w_2_0, .bytes [100, 111, 109, 97, 105, 110], .u64Le ((Int.fdiv ((Int.ofNat i_0)) (2))), .bytes [99, 111, 109, 112, 111, 110, 101, 110, 116], .u64Le (1)]) (w_1_0) w_13_0 ∧
  0 ≤ 0

def scope_639 (backend : MxxRuntime.BackendContext) (hashModel : MxxRuntime.HashModel) (params : Params) (i_0 : Nat) (_ : Nat) (i_2 : Nat) (inputs : ByteArray × Int × mxxMat1 × mxxMat1 × mxxMat1 × mxxMat1 × Unit) (outputs : mxxMat2 × mxxMat2 × Unit) : Prop :=
  let _params := params
  let _backend := backend
  let w_1_0 : ByteArray := inputs.1
  let w_2_0 : Int := inputs.2.1
  let w_5_0 : mxxMat1 := inputs.2.2.1
  let w_7_0 : mxxMat1 := inputs.2.2.2.1
  let w_14_0 : mxxMat1 := inputs.2.2.2.2.1
  let w_16_0 : mxxMat1 := inputs.2.2.2.2.2.1
  let w_0_0 : mxxMat2 := (MxxRuntime.unitRow ((Int.ofNat i_2)) : mxxMat2)
  ∃ (w_3_0 : mxxMat1),
    let w_4_0 : Int := (Int.fdiv ((Int.ofNat i_2)) (25))
    ∃ (w_6_0 : mxxMat3),
      ∃ (w_8_0 : mxxMat3),
        ∃ (w_9_0 : mxxMat3),
          ∃ (w_10_0 : mxxMat4),
            ∃ (w_11_0 : mxxMat4),
              let w_12_0 : mxxMat3 := MxxRuntime.matrixMul w_3_0 w_11_0
              ∃ (w_13_0 : mxxMat1),
                ∃ (w_15_0 : mxxMat3),
                  ∃ (w_17_0 : mxxMat3),
                    ∃ (w_18_0 : mxxMat3),
                      ∃ (w_19_0 : mxxMat4),
                        ∃ (w_20_0 : mxxMat4),
                          let w_21_0 : mxxMat3 := MxxRuntime.matrixMul w_13_0 w_20_0
                          let w_22_0 : mxxMat3 := MxxRuntime.matrixAdd w_12_0 w_21_0
                          ∃ (w_23_0 : mxxMat2),
                            ∃ (w_24_0 : mxxMat1),
                              let w_25_0 : mxxMat3 := MxxRuntime.matrixMul w_24_0 w_11_0
                              ∃ (w_26_0 : mxxMat1),
                                let w_27_0 : mxxMat3 := MxxRuntime.matrixMul w_26_0 w_20_0
                                let w_28_0 : mxxMat3 := MxxRuntime.matrixAdd w_25_0 w_27_0
                                ∃ (w_29_0 : mxxMat2),
                                  scope_639.constraints_0 backend hashModel i_0 i_2 w_1_0 w_2_0 w_5_0 w_7_0 w_3_0 w_4_0 w_6_0 w_8_0 w_9_0 w_10_0 w_11_0 w_13_0 ∧
    scope_639.constraints_1 backend hashModel i_0 i_2 w_1_0 w_2_0 w_14_0 w_16_0 w_0_0 w_4_0 w_15_0 w_17_0 w_18_0 w_19_0 w_20_0 w_22_0 w_23_0 w_24_0 w_26_0 w_28_0 w_29_0 outputs

abbrev scope_1303.constraints_0 (w_1_0 : Fin 50 → mxxMat2) (w_8_0 : Fin 50 → mxxMat2) (w_4_0 : Int) (w_5_0 : mxxMat2) (w_6_0 : mxxMat2) (w_9_0 : mxxMat2) (w_10_0 : mxxMat2) (outputs : mxxMat2 × mxxMat2 × Unit) : Prop :=
  0 ≤ w_4_0 ∧
  w_4_0 < 50 ∧
  MxxRuntime.familyGetDynamic w_1_0 w_4_0 w_5_0 ∧
  0 ≤ w_4_0 ∧
  w_4_0 < 50 ∧
  MxxRuntime.familyGetDynamic w_8_0 w_4_0 w_9_0 ∧
  outputs = (w_6_0, (w_10_0, ()))

def scope_1303 (backend : MxxRuntime.BackendContext) (_ : MxxRuntime.HashModel) (params : Params) (_ : Nat) (_ : Nat) (i_2 : Nat) (inputs : mxxMat2 × mxxMat2 × (Fin 50 → mxxMat2) × (Fin 50 → mxxMat2) × Unit) (outputs : mxxMat2 × mxxMat2 × Unit) : Prop :=
  let _params := params
  let _backend := backend
  let w_0_0 : mxxMat2 := inputs.1
  let w_7_0 : mxxMat2 := inputs.2.1
  let w_1_0 : Fin 50 → mxxMat2 := inputs.2.2.1
  let w_8_0 : Fin 50 → mxxMat2 := inputs.2.2.2.1
  let w_2_0 : Int := (Int.ofNat i_2)
  let w_3_0 : Int := 2
  let w_4_0 : Int := (w_2_0 + w_3_0)
  ∃ (w_5_0 : mxxMat2),
    let w_6_0 : mxxMat2 := MxxRuntime.matrixAdd w_0_0 w_5_0
    ∃ (w_9_0 : mxxMat2),
      let w_10_0 : mxxMat2 := MxxRuntime.matrixAdd w_7_0 w_9_0
      scope_1303.constraints_0 w_1_0 w_8_0 w_4_0 w_5_0 w_6_0 w_9_0 w_10_0 outputs

abbrev scope_640.constraints_2 (backend : MxxRuntime.BackendContext) (i_2 : Nat) (w_13_0 : mxxMat1) (w_15_0 : mxxMat1) (w_0_0 : mxxMat2) (w_2_0 : Int) (w_9_0 : mxxMat4) (w_10_0 : mxxMat4) (w_14_0 : mxxMat3) (w_16_0 : mxxMat3) (w_17_0 : mxxMat3) (w_18_0 : mxxMat4) (w_19_0 : mxxMat4) (w_21_0 : mxxMat3) (w_22_0 : mxxMat2) (w_27_0 : mxxMat3) (w_28_0 : mxxMat2) (outputs : mxxMat2 × mxxMat2 × Unit) : Prop :=
  MxxRuntime.compactCenteredRebaseRuns 2048 w_9_0 w_10_0 ∧
  0 ≤ 0 ∧
  0 < 1 ∧
  1 ≤ 1 ∧
  (25) ≠ 0 ∧
  (25) ≠ 0 ∧
  0 ≤ (Int.fmod ((Int.ofNat i_2)) (25)) ∧
  (Int.fmod ((Int.ofNat i_2)) (25)) < (1 + (Int.fmod ((Int.ofNat i_2)) (25))) ∧
  (1 + (Int.fmod ((Int.ofNat i_2)) (25))) ≤ 25 ∧
  MxxRuntime.sliceMatrix w_13_0 0 1 (Int.fmod ((Int.ofNat i_2)) (25)) (1 + (Int.fmod ((Int.ofNat i_2)) (25))) w_14_0 ∧
  0 ≤ 0 ∧
  0 < 1 ∧
  1 ≤ 1 ∧
  (25) ≠ 0 ∧
  (25) ≠ 0 ∧
  0 ≤ (Int.fmod ((Int.ofNat i_2)) (25)) ∧
  (Int.fmod ((Int.ofNat i_2)) (25)) < (1 + (Int.fmod ((Int.ofNat i_2)) (25))) ∧
  (1 + (Int.fmod ((Int.ofNat i_2)) (25))) ≤ 25 ∧
  MxxRuntime.sliceMatrix w_15_0 0 1 (Int.fmod ((Int.ofNat i_2)) (25)) (1 + (Int.fmod ((Int.ofNat i_2)) (25))) w_16_0 ∧
  0 ≤ w_2_0 ∧
  w_2_0 < 2 ∧
  2 = 2 ∧
  MxxRuntime.select w_2_0 [w_14_0, w_16_0] w_17_0 ∧
  MxxRuntime.gadgetDecomposeRuns backend 4096 25 w_17_0 w_18_0 ∧
  MxxRuntime.compactCenteredRebaseRuns 2048 w_18_0 w_19_0 ∧
  MxxRuntime.tensorRuns w_0_0 w_21_0 w_22_0 ∧
  MxxRuntime.tensorRuns w_0_0 w_27_0 w_28_0 ∧
  outputs = (w_22_0, (w_28_0, ()))

abbrev scope_640.constraints_1 (backend : MxxRuntime.BackendContext) (hashModel : MxxRuntime.HashModel) (i_0 : Nat) (i_1 : Nat) (i_2 : Nat) (w_3_0 : ByteArray) (w_2_0 : Int) (w_5_0 : mxxMat3) (w_6_0 : mxxMat1) (w_7_0 : mxxMat3) (w_8_0 : mxxMat3) (w_9_0 : mxxMat4) : Prop :=
  (1100) ≠ 0 ∧
  (5) ≠ 0 ∧
  (25) ≠ 0 ∧
  (1100) ≠ 0 ∧
  (5) ≠ 0 ∧
  (25) ≠ 0 ∧
  (8800) ≠ 0 ∧
  (1100) ≠ 0 ∧
  (1100) ≠ 0 ∧
  (5) ≠ 0 ∧
  (25) ≠ 0 ∧
  (1100) ≠ 0 ∧
  (5) ≠ 0 ∧
  (25) ≠ 0 ∧
  (8800) ≠ 0 ∧
  (2) ≠ 0 ∧
  (2) ≠ 0 ∧
  MxxRuntime.hashSample (hashModel) ([114, 110, 115, 45, 98, 103, 103, 47, 114, 104, 115, 47, 82, 104, 115, 73, 100, 40, 52, 41, 47, 49, 47, 50]) ([.bytes [112, 97, 114, 97, 109, 101, 116, 101, 114, 115], .decimal (mxxNat4), .bytes [112, 114, 111, 103, 114, 97, 109], .decimal (mxxNat6), .bytes [109, 101, 109, 98, 101, 114], .integer (((2 * (Int.fdiv ((((1000 * (Int.fdiv (8800) (1100))) + ((25 * (Int.fdiv (8800) (1100))) * (Int.fdiv ((Int.fdiv ((Int.ofNat i_1)) (5))) (25)))) + ((Int.fdiv (8800) (1100)) * (Int.fmod ((Int.fdiv ((Int.ofNat i_1)) (5))) (25))))) (8800))) + (2 * (Int.fmod ((((1000 * (Int.fdiv (8800) (1100))) + ((25 * (Int.fdiv (8800) (1100))) * (Int.fdiv ((Int.fdiv ((Int.ofNat i_1)) (5))) (25)))) + ((Int.fdiv (8800) (1100)) * (Int.fmod ((Int.fdiv ((Int.ofNat i_1)) (5))) (25))))) (8800))))), .bytes [100, 111, 109, 97, 105, 110], .u64Le ((Int.fdiv ((Int.ofNat i_0)) (2))), .u64Le ((Int.fmod ((Int.ofNat i_0)) (2))), .bytes [99, 111, 109, 112, 111, 110, 101, 110, 116], .u64Le (1)]) (w_3_0) w_6_0 ∧
  0 ≤ 0 ∧
  0 < 1 ∧
  1 ≤ 1 ∧
  (25) ≠ 0 ∧
  (25) ≠ 0 ∧
  0 ≤ (Int.fmod ((Int.ofNat i_2)) (25)) ∧
  (Int.fmod ((Int.ofNat i_2)) (25)) < (1 + (Int.fmod ((Int.ofNat i_2)) (25))) ∧
  (1 + (Int.fmod ((Int.ofNat i_2)) (25))) ≤ 25 ∧
  MxxRuntime.sliceMatrix w_6_0 0 1 (Int.fmod ((Int.ofNat i_2)) (25)) (1 + (Int.fmod ((Int.ofNat i_2)) (25))) w_7_0 ∧
  0 ≤ w_2_0 ∧
  w_2_0 < 2 ∧
  2 = 2 ∧
  MxxRuntime.select w_2_0 [w_5_0, w_7_0] w_8_0 ∧
  MxxRuntime.gadgetDecomposeRuns backend 4096 25 w_8_0 w_9_0

abbrev scope_640.constraints_0 (hashModel : MxxRuntime.HashModel) (i_0 : Nat) (i_1 : Nat) (i_2 : Nat) (w_3_0 : ByteArray) (w_4_0 : mxxMat1) (w_5_0 : mxxMat3) : Prop :=
  0 ≤ ((Int.ofNat i_2)) ∧
  ((Int.ofNat i_2)) < 50 ∧
  (25) ≠ 0 ∧
  (1100) ≠ 0 ∧
  (1100) ≠ 0 ∧
  (5) ≠ 0 ∧
  (25) ≠ 0 ∧
  (1100) ≠ 0 ∧
  (5) ≠ 0 ∧
  (25) ≠ 0 ∧
  (8800) ≠ 0 ∧
  (1100) ≠ 0 ∧
  (1100) ≠ 0 ∧
  (5) ≠ 0 ∧
  (25) ≠ 0 ∧
  (1100) ≠ 0 ∧
  (5) ≠ 0 ∧
  (25) ≠ 0 ∧
  (8800) ≠ 0 ∧
  (2) ≠ 0 ∧
  (2) ≠ 0 ∧
  MxxRuntime.hashSample (hashModel) ([114, 110, 115, 45, 98, 103, 103, 47, 114, 104, 115, 47, 82, 104, 115, 73, 100, 40, 52, 41, 47, 49, 47, 50]) ([.bytes [112, 97, 114, 97, 109, 101, 116, 101, 114, 115], .decimal (mxxNat4), .bytes [112, 114, 111, 103, 114, 97, 109], .decimal (mxxNat6), .bytes [109, 101, 109, 98, 101, 114], .integer (((2 * (Int.fdiv ((((1000 * (Int.fdiv (8800) (1100))) + ((25 * (Int.fdiv (8800) (1100))) * (Int.fdiv ((Int.fdiv ((Int.ofNat i_1)) (5))) (25)))) + ((Int.fdiv (8800) (1100)) * (Int.fmod ((Int.fdiv ((Int.ofNat i_1)) (5))) (25))))) (8800))) + (2 * (Int.fmod ((((1000 * (Int.fdiv (8800) (1100))) + ((25 * (Int.fdiv (8800) (1100))) * (Int.fdiv ((Int.fdiv ((Int.ofNat i_1)) (5))) (25)))) + ((Int.fdiv (8800) (1100)) * (Int.fmod ((Int.fdiv ((Int.ofNat i_1)) (5))) (25))))) (8800))))), .bytes [100, 111, 109, 97, 105, 110], .u64Le ((Int.fdiv ((Int.ofNat i_0)) (2))), .u64Le ((Int.fmod ((Int.ofNat i_0)) (2))), .bytes [99, 111, 109, 112, 111, 110, 101, 110, 116], .u64Le (0)]) (w_3_0) w_4_0 ∧
  0 ≤ 0 ∧
  0 < 1 ∧
  1 ≤ 1 ∧
  (25) ≠ 0 ∧
  (25) ≠ 0 ∧
  0 ≤ (Int.fmod ((Int.ofNat i_2)) (25)) ∧
  (Int.fmod ((Int.ofNat i_2)) (25)) < (1 + (Int.fmod ((Int.ofNat i_2)) (25))) ∧
  (1 + (Int.fmod ((Int.ofNat i_2)) (25))) ≤ 25 ∧
  MxxRuntime.sliceMatrix w_4_0 0 1 (Int.fmod ((Int.ofNat i_2)) (25)) (1 + (Int.fmod ((Int.ofNat i_2)) (25))) w_5_0 ∧
  (1100) ≠ 0

def scope_640 (backend : MxxRuntime.BackendContext) (hashModel : MxxRuntime.HashModel) (params : Params) (i_0 : Nat) (i_1 : Nat) (i_2 : Nat) (inputs : mxxMat1 × ByteArray × mxxMat1 × mxxMat1 × mxxMat1 × mxxMat1 × mxxMat1 × Unit) (outputs : mxxMat2 × mxxMat2 × Unit) : Prop :=
  let _params := params
  let _backend := backend
  let w_1_0 : mxxMat1 := inputs.1
  let w_3_0 : ByteArray := inputs.2.1
  let w_12_0 : mxxMat1 := inputs.2.2.1
  let w_13_0 : mxxMat1 := inputs.2.2.2.1
  let w_15_0 : mxxMat1 := inputs.2.2.2.2.1
  let w_23_0 : mxxMat1 := inputs.2.2.2.2.2.1
  let w_25_0 : mxxMat1 := inputs.2.2.2.2.2.2.1
  let w_0_0 : mxxMat2 := (MxxRuntime.unitRow ((Int.ofNat i_2)) : mxxMat2)
  let w_2_0 : Int := (Int.fdiv ((Int.ofNat i_2)) (25))
  ∃ (w_4_0 : mxxMat1),
    ∃ (w_5_0 : mxxMat3),
      ∃ (w_6_0 : mxxMat1),
        ∃ (w_7_0 : mxxMat3),
          ∃ (w_8_0 : mxxMat3),
            ∃ (w_9_0 : mxxMat4),
              ∃ (w_10_0 : mxxMat4),
                let w_11_0 : mxxMat3 := MxxRuntime.matrixMul w_1_0 w_10_0
                ∃ (w_14_0 : mxxMat3),
                  ∃ (w_16_0 : mxxMat3),
                    ∃ (w_17_0 : mxxMat3),
                      ∃ (w_18_0 : mxxMat4),
                        ∃ (w_19_0 : mxxMat4),
                          let w_20_0 : mxxMat3 := MxxRuntime.matrixMul w_12_0 w_19_0
                          let w_21_0 : mxxMat3 := MxxRuntime.matrixAdd w_11_0 w_20_0
                          ∃ (w_22_0 : mxxMat2),
                            let w_24_0 : mxxMat3 := MxxRuntime.matrixMul w_23_0 w_10_0
                            let w_26_0 : mxxMat3 := MxxRuntime.matrixMul w_25_0 w_19_0
                            let w_27_0 : mxxMat3 := MxxRuntime.matrixAdd w_24_0 w_26_0
                            ∃ (w_28_0 : mxxMat2),
                              scope_640.constraints_0 hashModel i_0 i_1 i_2 w_3_0 w_4_0 w_5_0 ∧
    scope_640.constraints_1 backend hashModel i_0 i_1 i_2 w_3_0 w_2_0 w_5_0 w_6_0 w_7_0 w_8_0 w_9_0 ∧
    scope_640.constraints_2 backend i_2 w_13_0 w_15_0 w_0_0 w_2_0 w_9_0 w_10_0 w_14_0 w_16_0 w_17_0 w_18_0 w_19_0 w_21_0 w_22_0 w_27_0 w_28_0 outputs

abbrev scope_1304.constraints_0 (w_1_0 : Fin 50 → mxxMat2) (w_8_0 : Fin 50 → mxxMat2) (w_4_0 : Int) (w_5_0 : mxxMat2) (w_6_0 : mxxMat2) (w_9_0 : mxxMat2) (w_10_0 : mxxMat2) (outputs : mxxMat2 × mxxMat2 × Unit) : Prop :=
  0 ≤ w_4_0 ∧
  w_4_0 < 50 ∧
  MxxRuntime.familyGetDynamic w_1_0 w_4_0 w_5_0 ∧
  0 ≤ w_4_0 ∧
  w_4_0 < 50 ∧
  MxxRuntime.familyGetDynamic w_8_0 w_4_0 w_9_0 ∧
  outputs = (w_6_0, (w_10_0, ()))

def scope_1304 (backend : MxxRuntime.BackendContext) (_ : MxxRuntime.HashModel) (params : Params) (_ : Nat) (_ : Nat) (i_2 : Nat) (inputs : mxxMat2 × mxxMat2 × (Fin 50 → mxxMat2) × (Fin 50 → mxxMat2) × Unit) (outputs : mxxMat2 × mxxMat2 × Unit) : Prop :=
  let _params := params
  let _backend := backend
  let w_0_0 : mxxMat2 := inputs.1
  let w_7_0 : mxxMat2 := inputs.2.1
  let w_1_0 : Fin 50 → mxxMat2 := inputs.2.2.1
  let w_8_0 : Fin 50 → mxxMat2 := inputs.2.2.2.1
  let w_2_0 : Int := (Int.ofNat i_2)
  let w_3_0 : Int := 2
  let w_4_0 : Int := (w_2_0 + w_3_0)
  ∃ (w_5_0 : mxxMat2),
    let w_6_0 : mxxMat2 := MxxRuntime.matrixAdd w_0_0 w_5_0
    ∃ (w_9_0 : mxxMat2),
      let w_10_0 : mxxMat2 := MxxRuntime.matrixAdd w_7_0 w_9_0
      scope_1304.constraints_0 w_1_0 w_8_0 w_4_0 w_5_0 w_6_0 w_9_0 w_10_0 outputs

abbrev scope_807.constraints_1 (backend : MxxRuntime.BackendContext) (hashModel : MxxRuntime.HashModel) (i_0 : Nat) (i_3 : Nat) (w_1_0 : ByteArray) (w_2_0 : Int) (w_14_0 : mxxMat1) (w_16_0 : mxxMat1) (w_0_0 : mxxMat2) (w_4_0 : Int) (w_15_0 : mxxMat3) (w_17_0 : mxxMat3) (w_18_0 : mxxMat3) (w_19_0 : mxxMat4) (w_20_0 : mxxMat4) (w_22_0 : mxxMat3) (w_23_0 : mxxMat2) (w_24_0 : mxxMat1) (w_26_0 : mxxMat1) (w_28_0 : mxxMat3) (w_29_0 : mxxMat2) (outputs : mxxMat2 × mxxMat2 × Unit) : Prop :=
  0 < 1 ∧
  1 ≤ 1 ∧
  (25) ≠ 0 ∧
  (25) ≠ 0 ∧
  0 ≤ (Int.fmod ((Int.ofNat i_3)) (25)) ∧
  (Int.fmod ((Int.ofNat i_3)) (25)) < (1 + (Int.fmod ((Int.ofNat i_3)) (25))) ∧
  (1 + (Int.fmod ((Int.ofNat i_3)) (25))) ≤ 25 ∧
  MxxRuntime.sliceMatrix w_14_0 0 1 (Int.fmod ((Int.ofNat i_3)) (25)) (1 + (Int.fmod ((Int.ofNat i_3)) (25))) w_15_0 ∧
  0 ≤ 0 ∧
  0 < 1 ∧
  1 ≤ 1 ∧
  (25) ≠ 0 ∧
  (25) ≠ 0 ∧
  0 ≤ (Int.fmod ((Int.ofNat i_3)) (25)) ∧
  (Int.fmod ((Int.ofNat i_3)) (25)) < (1 + (Int.fmod ((Int.ofNat i_3)) (25))) ∧
  (1 + (Int.fmod ((Int.ofNat i_3)) (25))) ≤ 25 ∧
  MxxRuntime.sliceMatrix w_16_0 0 1 (Int.fmod ((Int.ofNat i_3)) (25)) (1 + (Int.fmod ((Int.ofNat i_3)) (25))) w_17_0 ∧
  0 ≤ w_4_0 ∧
  w_4_0 < 2 ∧
  2 = 2 ∧
  MxxRuntime.select w_4_0 [w_15_0, w_17_0] w_18_0 ∧
  MxxRuntime.gadgetDecomposeRuns backend 4096 25 w_18_0 w_19_0 ∧
  MxxRuntime.compactCenteredRebaseRuns 2048 w_19_0 w_20_0 ∧
  MxxRuntime.tensorRuns w_0_0 w_22_0 w_23_0 ∧
  (2) ≠ 0 ∧
  MxxRuntime.hashSample (hashModel) ([114, 110, 115, 45, 98, 103, 103, 47, 114, 111, 111, 116, 45, 105, 110, 112, 117, 116, 47, 100, 105, 111, 50, 47, 108, 97, 98, 101, 108, 45, 48]) ([.bytes [109, 101, 109, 98, 101, 114], .integer w_2_0, .bytes [100, 111, 109, 97, 105, 110], .u64Le ((Int.fdiv ((Int.ofNat i_0)) (2))), .bytes [99, 111, 109, 112, 111, 110, 101, 110, 116], .u64Le (2)]) (w_1_0) w_24_0 ∧
  (2) ≠ 0 ∧
  MxxRuntime.hashSample (hashModel) ([114, 110, 115, 45, 98, 103, 103, 47, 114, 111, 111, 116, 45, 105, 110, 112, 117, 116, 47, 100, 105, 111, 50, 47, 108, 97, 98, 101, 108, 45, 48]) ([.bytes [109, 101, 109, 98, 101, 114], .integer w_2_0, .bytes [100, 111, 109, 97, 105, 110], .u64Le ((Int.fdiv ((Int.ofNat i_0)) (2))), .bytes [99, 111, 109, 112, 111, 110, 101, 110, 116], .u64Le (3)]) (w_1_0) w_26_0 ∧
  MxxRuntime.tensorRuns w_0_0 w_28_0 w_29_0 ∧
  outputs = (w_23_0, (w_29_0, ()))

abbrev scope_807.constraints_0 (backend : MxxRuntime.BackendContext) (hashModel : MxxRuntime.HashModel) (i_0 : Nat) (i_3 : Nat) (w_1_0 : ByteArray) (w_2_0 : Int) (w_5_0 : mxxMat1) (w_7_0 : mxxMat1) (w_3_0 : mxxMat1) (w_4_0 : Int) (w_6_0 : mxxMat3) (w_8_0 : mxxMat3) (w_9_0 : mxxMat3) (w_10_0 : mxxMat4) (w_11_0 : mxxMat4) (w_13_0 : mxxMat1) : Prop :=
  0 ≤ ((Int.ofNat i_3)) ∧
  ((Int.ofNat i_3)) < 50 ∧
  (2) ≠ 0 ∧
  MxxRuntime.hashSample (hashModel) ([114, 110, 115, 45, 98, 103, 103, 47, 114, 111, 111, 116, 45, 105, 110, 112, 117, 116, 47, 100, 105, 111, 50, 47, 108, 97, 98, 101, 108, 45, 48]) ([.bytes [109, 101, 109, 98, 101, 114], .integer w_2_0, .bytes [100, 111, 109, 97, 105, 110], .u64Le ((Int.fdiv ((Int.ofNat i_0)) (2))), .bytes [99, 111, 109, 112, 111, 110, 101, 110, 116], .u64Le (0)]) (w_1_0) w_3_0 ∧
  (25) ≠ 0 ∧
  0 ≤ 0 ∧
  0 < 1 ∧
  1 ≤ 1 ∧
  (25) ≠ 0 ∧
  (25) ≠ 0 ∧
  0 ≤ (Int.fmod ((Int.ofNat i_3)) (25)) ∧
  (Int.fmod ((Int.ofNat i_3)) (25)) < (1 + (Int.fmod ((Int.ofNat i_3)) (25))) ∧
  (1 + (Int.fmod ((Int.ofNat i_3)) (25))) ≤ 25 ∧
  MxxRuntime.sliceMatrix w_5_0 0 1 (Int.fmod ((Int.ofNat i_3)) (25)) (1 + (Int.fmod ((Int.ofNat i_3)) (25))) w_6_0 ∧
  0 ≤ 0 ∧
  0 < 1 ∧
  1 ≤ 1 ∧
  (25) ≠ 0 ∧
  (25) ≠ 0 ∧
  0 ≤ (Int.fmod ((Int.ofNat i_3)) (25)) ∧
  (Int.fmod ((Int.ofNat i_3)) (25)) < (1 + (Int.fmod ((Int.ofNat i_3)) (25))) ∧
  (1 + (Int.fmod ((Int.ofNat i_3)) (25))) ≤ 25 ∧
  MxxRuntime.sliceMatrix w_7_0 0 1 (Int.fmod ((Int.ofNat i_3)) (25)) (1 + (Int.fmod ((Int.ofNat i_3)) (25))) w_8_0 ∧
  0 ≤ w_4_0 ∧
  w_4_0 < 2 ∧
  2 = 2 ∧
  MxxRuntime.select w_4_0 [w_6_0, w_8_0] w_9_0 ∧
  MxxRuntime.gadgetDecomposeRuns backend 4096 25 w_9_0 w_10_0 ∧
  MxxRuntime.compactCenteredRebaseRuns 2048 w_10_0 w_11_0 ∧
  (2) ≠ 0 ∧
  MxxRuntime.hashSample (hashModel) ([114, 110, 115, 45, 98, 103, 103, 47, 114, 111, 111, 116, 45, 105, 110, 112, 117, 116, 47, 100, 105, 111, 50, 47, 108, 97, 98, 101, 108, 45, 48]) ([.bytes [109, 101, 109, 98, 101, 114], .integer w_2_0, .bytes [100, 111, 109, 97, 105, 110], .u64Le ((Int.fdiv ((Int.ofNat i_0)) (2))), .bytes [99, 111, 109, 112, 111, 110, 101, 110, 116], .u64Le (1)]) (w_1_0) w_13_0 ∧
  0 ≤ 0

def scope_807 (backend : MxxRuntime.BackendContext) (hashModel : MxxRuntime.HashModel) (params : Params) (i_0 : Nat) (_ : Nat) (_ : Nat) (i_3 : Nat) (inputs : ByteArray × Int × mxxMat1 × mxxMat1 × mxxMat1 × mxxMat1 × Unit) (outputs : mxxMat2 × mxxMat2 × Unit) : Prop :=
  let _params := params
  let _backend := backend
  let w_1_0 : ByteArray := inputs.1
  let w_2_0 : Int := inputs.2.1
  let w_5_0 : mxxMat1 := inputs.2.2.1
  let w_7_0 : mxxMat1 := inputs.2.2.2.1
  let w_14_0 : mxxMat1 := inputs.2.2.2.2.1
  let w_16_0 : mxxMat1 := inputs.2.2.2.2.2.1
  let w_0_0 : mxxMat2 := (MxxRuntime.unitRow ((Int.ofNat i_3)) : mxxMat2)
  ∃ (w_3_0 : mxxMat1),
    let w_4_0 : Int := (Int.fdiv ((Int.ofNat i_3)) (25))
    ∃ (w_6_0 : mxxMat3),
      ∃ (w_8_0 : mxxMat3),
        ∃ (w_9_0 : mxxMat3),
          ∃ (w_10_0 : mxxMat4),
            ∃ (w_11_0 : mxxMat4),
              let w_12_0 : mxxMat3 := MxxRuntime.matrixMul w_3_0 w_11_0
              ∃ (w_13_0 : mxxMat1),
                ∃ (w_15_0 : mxxMat3),
                  ∃ (w_17_0 : mxxMat3),
                    ∃ (w_18_0 : mxxMat3),
                      ∃ (w_19_0 : mxxMat4),
                        ∃ (w_20_0 : mxxMat4),
                          let w_21_0 : mxxMat3 := MxxRuntime.matrixMul w_13_0 w_20_0
                          let w_22_0 : mxxMat3 := MxxRuntime.matrixAdd w_12_0 w_21_0
                          ∃ (w_23_0 : mxxMat2),
                            ∃ (w_24_0 : mxxMat1),
                              let w_25_0 : mxxMat3 := MxxRuntime.matrixMul w_24_0 w_11_0
                              ∃ (w_26_0 : mxxMat1),
                                let w_27_0 : mxxMat3 := MxxRuntime.matrixMul w_26_0 w_20_0
                                let w_28_0 : mxxMat3 := MxxRuntime.matrixAdd w_25_0 w_27_0
                                ∃ (w_29_0 : mxxMat2),
                                  scope_807.constraints_0 backend hashModel i_0 i_3 w_1_0 w_2_0 w_5_0 w_7_0 w_3_0 w_4_0 w_6_0 w_8_0 w_9_0 w_10_0 w_11_0 w_13_0 ∧
    scope_807.constraints_1 backend hashModel i_0 i_3 w_1_0 w_2_0 w_14_0 w_16_0 w_0_0 w_4_0 w_15_0 w_17_0 w_18_0 w_19_0 w_20_0 w_22_0 w_23_0 w_24_0 w_26_0 w_28_0 w_29_0 outputs

abbrev scope_1528.constraints_0 (w_1_0 : Fin 50 → mxxMat2) (w_8_0 : Fin 50 → mxxMat2) (w_4_0 : Int) (w_5_0 : mxxMat2) (w_6_0 : mxxMat2) (w_9_0 : mxxMat2) (w_10_0 : mxxMat2) (outputs : mxxMat2 × mxxMat2 × Unit) : Prop :=
  0 ≤ w_4_0 ∧
  w_4_0 < 50 ∧
  MxxRuntime.familyGetDynamic w_1_0 w_4_0 w_5_0 ∧
  0 ≤ w_4_0 ∧
  w_4_0 < 50 ∧
  MxxRuntime.familyGetDynamic w_8_0 w_4_0 w_9_0 ∧
  outputs = (w_6_0, (w_10_0, ()))

def scope_1528 (backend : MxxRuntime.BackendContext) (_ : MxxRuntime.HashModel) (params : Params) (_ : Nat) (_ : Nat) (_ : Nat) (i_3 : Nat) (inputs : mxxMat2 × mxxMat2 × (Fin 50 → mxxMat2) × (Fin 50 → mxxMat2) × Unit) (outputs : mxxMat2 × mxxMat2 × Unit) : Prop :=
  let _params := params
  let _backend := backend
  let w_0_0 : mxxMat2 := inputs.1
  let w_7_0 : mxxMat2 := inputs.2.1
  let w_1_0 : Fin 50 → mxxMat2 := inputs.2.2.1
  let w_8_0 : Fin 50 → mxxMat2 := inputs.2.2.2.1
  let w_2_0 : Int := (Int.ofNat i_3)
  let w_3_0 : Int := 2
  let w_4_0 : Int := (w_2_0 + w_3_0)
  ∃ (w_5_0 : mxxMat2),
    let w_6_0 : mxxMat2 := MxxRuntime.matrixAdd w_0_0 w_5_0
    ∃ (w_9_0 : mxxMat2),
      let w_10_0 : mxxMat2 := MxxRuntime.matrixAdd w_7_0 w_9_0
      scope_1528.constraints_0 w_1_0 w_8_0 w_4_0 w_5_0 w_6_0 w_9_0 w_10_0 outputs

abbrev scope_808.constraints_2 (backend : MxxRuntime.BackendContext) (i_3 : Nat) (w_13_0 : mxxMat1) (w_15_0 : mxxMat1) (w_0_0 : mxxMat2) (w_2_0 : Int) (w_9_0 : mxxMat4) (w_10_0 : mxxMat4) (w_14_0 : mxxMat3) (w_16_0 : mxxMat3) (w_17_0 : mxxMat3) (w_18_0 : mxxMat4) (w_19_0 : mxxMat4) (w_21_0 : mxxMat3) (w_22_0 : mxxMat2) (w_27_0 : mxxMat3) (w_28_0 : mxxMat2) (outputs : mxxMat2 × mxxMat2 × Unit) : Prop :=
  MxxRuntime.compactCenteredRebaseRuns 2048 w_9_0 w_10_0 ∧
  0 ≤ 0 ∧
  0 < 1 ∧
  1 ≤ 1 ∧
  (25) ≠ 0 ∧
  (25) ≠ 0 ∧
  0 ≤ (Int.fmod ((Int.ofNat i_3)) (25)) ∧
  (Int.fmod ((Int.ofNat i_3)) (25)) < (1 + (Int.fmod ((Int.ofNat i_3)) (25))) ∧
  (1 + (Int.fmod ((Int.ofNat i_3)) (25))) ≤ 25 ∧
  MxxRuntime.sliceMatrix w_13_0 0 1 (Int.fmod ((Int.ofNat i_3)) (25)) (1 + (Int.fmod ((Int.ofNat i_3)) (25))) w_14_0 ∧
  0 ≤ 0 ∧
  0 < 1 ∧
  1 ≤ 1 ∧
  (25) ≠ 0 ∧
  (25) ≠ 0 ∧
  0 ≤ (Int.fmod ((Int.ofNat i_3)) (25)) ∧
  (Int.fmod ((Int.ofNat i_3)) (25)) < (1 + (Int.fmod ((Int.ofNat i_3)) (25))) ∧
  (1 + (Int.fmod ((Int.ofNat i_3)) (25))) ≤ 25 ∧
  MxxRuntime.sliceMatrix w_15_0 0 1 (Int.fmod ((Int.ofNat i_3)) (25)) (1 + (Int.fmod ((Int.ofNat i_3)) (25))) w_16_0 ∧
  0 ≤ w_2_0 ∧
  w_2_0 < 2 ∧
  2 = 2 ∧
  MxxRuntime.select w_2_0 [w_14_0, w_16_0] w_17_0 ∧
  MxxRuntime.gadgetDecomposeRuns backend 4096 25 w_17_0 w_18_0 ∧
  MxxRuntime.compactCenteredRebaseRuns 2048 w_18_0 w_19_0 ∧
  MxxRuntime.tensorRuns w_0_0 w_21_0 w_22_0 ∧
  MxxRuntime.tensorRuns w_0_0 w_27_0 w_28_0 ∧
  outputs = (w_22_0, (w_28_0, ()))

abbrev scope_808.constraints_1 (backend : MxxRuntime.BackendContext) (hashModel : MxxRuntime.HashModel) (i_0 : Nat) (i_1 : Nat) (i_2 : Nat) (i_3 : Nat) (w_3_0 : ByteArray) (w_2_0 : Int) (w_5_0 : mxxMat3) (w_6_0 : mxxMat1) (w_7_0 : mxxMat3) (w_8_0 : mxxMat3) (w_9_0 : mxxMat4) : Prop :=
  (1100) ≠ 0 ∧
  (5) ≠ 0 ∧
  (25) ≠ 0 ∧
  (1100) ≠ 0 ∧
  (5) ≠ 0 ∧
  (25) ≠ 0 ∧
  (8800) ≠ 0 ∧
  (1100) ≠ 0 ∧
  (1100) ≠ 0 ∧
  (5) ≠ 0 ∧
  (25) ≠ 0 ∧
  (1100) ≠ 0 ∧
  (5) ≠ 0 ∧
  (25) ≠ 0 ∧
  (8800) ≠ 0 ∧
  (2) ≠ 0 ∧
  (2) ≠ 0 ∧
  MxxRuntime.hashSample (hashModel) ([114, 110, 115, 45, 98, 103, 103, 47, 114, 104, 115, 47, 82, 104, 115, 73, 100, 40, 52, 41, 47, 49, 47, 50]) ([.bytes [112, 97, 114, 97, 109, 101, 116, 101, 114, 115], .decimal (mxxNat4), .bytes [112, 114, 111, 103, 114, 97, 109], .decimal (mxxNat6), .bytes [109, 101, 109, 98, 101, 114], .integer ((((1 + (Int.ofNat i_2)) + (2 * (Int.fdiv ((((1000 * (Int.fdiv (8800) (1100))) + ((25 * (Int.fdiv (8800) (1100))) * (Int.fdiv ((Int.fdiv ((Int.ofNat i_1)) (5))) (25)))) + ((Int.fdiv (8800) (1100)) * (Int.fmod ((Int.fdiv ((Int.ofNat i_1)) (5))) (25))))) (8800)))) + (2 * (Int.fmod ((((1000 * (Int.fdiv (8800) (1100))) + ((25 * (Int.fdiv (8800) (1100))) * (Int.fdiv ((Int.fdiv ((Int.ofNat i_1)) (5))) (25)))) + ((Int.fdiv (8800) (1100)) * (Int.fmod ((Int.fdiv ((Int.ofNat i_1)) (5))) (25))))) (8800))))), .bytes [100, 111, 109, 97, 105, 110], .u64Le ((Int.fdiv ((Int.ofNat i_0)) (2))), .u64Le ((Int.fmod ((Int.ofNat i_0)) (2))), .bytes [99, 111, 109, 112, 111, 110, 101, 110, 116], .u64Le (1)]) (w_3_0) w_6_0 ∧
  0 ≤ 0 ∧
  0 < 1 ∧
  1 ≤ 1 ∧
  (25) ≠ 0 ∧
  (25) ≠ 0 ∧
  0 ≤ (Int.fmod ((Int.ofNat i_3)) (25)) ∧
  (Int.fmod ((Int.ofNat i_3)) (25)) < (1 + (Int.fmod ((Int.ofNat i_3)) (25))) ∧
  (1 + (Int.fmod ((Int.ofNat i_3)) (25))) ≤ 25 ∧
  MxxRuntime.sliceMatrix w_6_0 0 1 (Int.fmod ((Int.ofNat i_3)) (25)) (1 + (Int.fmod ((Int.ofNat i_3)) (25))) w_7_0 ∧
  0 ≤ w_2_0 ∧
  w_2_0 < 2 ∧
  2 = 2 ∧
  MxxRuntime.select w_2_0 [w_5_0, w_7_0] w_8_0 ∧
  MxxRuntime.gadgetDecomposeRuns backend 4096 25 w_8_0 w_9_0

abbrev scope_808.constraints_0 (hashModel : MxxRuntime.HashModel) (i_0 : Nat) (i_1 : Nat) (i_2 : Nat) (i_3 : Nat) (w_3_0 : ByteArray) (w_4_0 : mxxMat1) (w_5_0 : mxxMat3) : Prop :=
  0 ≤ ((Int.ofNat i_3)) ∧
  ((Int.ofNat i_3)) < 50 ∧
  (25) ≠ 0 ∧
  (1100) ≠ 0 ∧
  (1100) ≠ 0 ∧
  (5) ≠ 0 ∧
  (25) ≠ 0 ∧
  (1100) ≠ 0 ∧
  (5) ≠ 0 ∧
  (25) ≠ 0 ∧
  (8800) ≠ 0 ∧
  (1100) ≠ 0 ∧
  (1100) ≠ 0 ∧
  (5) ≠ 0 ∧
  (25) ≠ 0 ∧
  (1100) ≠ 0 ∧
  (5) ≠ 0 ∧
  (25) ≠ 0 ∧
  (8800) ≠ 0 ∧
  (2) ≠ 0 ∧
  (2) ≠ 0 ∧
  MxxRuntime.hashSample (hashModel) ([114, 110, 115, 45, 98, 103, 103, 47, 114, 104, 115, 47, 82, 104, 115, 73, 100, 40, 52, 41, 47, 49, 47, 50]) ([.bytes [112, 97, 114, 97, 109, 101, 116, 101, 114, 115], .decimal (mxxNat4), .bytes [112, 114, 111, 103, 114, 97, 109], .decimal (mxxNat6), .bytes [109, 101, 109, 98, 101, 114], .integer ((((1 + (Int.ofNat i_2)) + (2 * (Int.fdiv ((((1000 * (Int.fdiv (8800) (1100))) + ((25 * (Int.fdiv (8800) (1100))) * (Int.fdiv ((Int.fdiv ((Int.ofNat i_1)) (5))) (25)))) + ((Int.fdiv (8800) (1100)) * (Int.fmod ((Int.fdiv ((Int.ofNat i_1)) (5))) (25))))) (8800)))) + (2 * (Int.fmod ((((1000 * (Int.fdiv (8800) (1100))) + ((25 * (Int.fdiv (8800) (1100))) * (Int.fdiv ((Int.fdiv ((Int.ofNat i_1)) (5))) (25)))) + ((Int.fdiv (8800) (1100)) * (Int.fmod ((Int.fdiv ((Int.ofNat i_1)) (5))) (25))))) (8800))))), .bytes [100, 111, 109, 97, 105, 110], .u64Le ((Int.fdiv ((Int.ofNat i_0)) (2))), .u64Le ((Int.fmod ((Int.ofNat i_0)) (2))), .bytes [99, 111, 109, 112, 111, 110, 101, 110, 116], .u64Le (0)]) (w_3_0) w_4_0 ∧
  0 ≤ 0 ∧
  0 < 1 ∧
  1 ≤ 1 ∧
  (25) ≠ 0 ∧
  (25) ≠ 0 ∧
  0 ≤ (Int.fmod ((Int.ofNat i_3)) (25)) ∧
  (Int.fmod ((Int.ofNat i_3)) (25)) < (1 + (Int.fmod ((Int.ofNat i_3)) (25))) ∧
  (1 + (Int.fmod ((Int.ofNat i_3)) (25))) ≤ 25 ∧
  MxxRuntime.sliceMatrix w_4_0 0 1 (Int.fmod ((Int.ofNat i_3)) (25)) (1 + (Int.fmod ((Int.ofNat i_3)) (25))) w_5_0 ∧
  (1100) ≠ 0

def scope_808 (backend : MxxRuntime.BackendContext) (hashModel : MxxRuntime.HashModel) (params : Params) (i_0 : Nat) (i_1 : Nat) (i_2 : Nat) (i_3 : Nat) (inputs : mxxMat1 × ByteArray × mxxMat1 × mxxMat1 × mxxMat1 × mxxMat1 × mxxMat1 × Unit) (outputs : mxxMat2 × mxxMat2 × Unit) : Prop :=
  let _params := params
  let _backend := backend
  let w_1_0 : mxxMat1 := inputs.1
  let w_3_0 : ByteArray := inputs.2.1
  let w_12_0 : mxxMat1 := inputs.2.2.1
  let w_13_0 : mxxMat1 := inputs.2.2.2.1
  let w_15_0 : mxxMat1 := inputs.2.2.2.2.1
  let w_23_0 : mxxMat1 := inputs.2.2.2.2.2.1
  let w_25_0 : mxxMat1 := inputs.2.2.2.2.2.2.1
  let w_0_0 : mxxMat2 := (MxxRuntime.unitRow ((Int.ofNat i_3)) : mxxMat2)
  let w_2_0 : Int := (Int.fdiv ((Int.ofNat i_3)) (25))
  ∃ (w_4_0 : mxxMat1),
    ∃ (w_5_0 : mxxMat3),
      ∃ (w_6_0 : mxxMat1),
        ∃ (w_7_0 : mxxMat3),
          ∃ (w_8_0 : mxxMat3),
            ∃ (w_9_0 : mxxMat4),
              ∃ (w_10_0 : mxxMat4),
                let w_11_0 : mxxMat3 := MxxRuntime.matrixMul w_1_0 w_10_0
                ∃ (w_14_0 : mxxMat3),
                  ∃ (w_16_0 : mxxMat3),
                    ∃ (w_17_0 : mxxMat3),
                      ∃ (w_18_0 : mxxMat4),
                        ∃ (w_19_0 : mxxMat4),
                          let w_20_0 : mxxMat3 := MxxRuntime.matrixMul w_12_0 w_19_0
                          let w_21_0 : mxxMat3 := MxxRuntime.matrixAdd w_11_0 w_20_0
                          ∃ (w_22_0 : mxxMat2),
                            let w_24_0 : mxxMat3 := MxxRuntime.matrixMul w_23_0 w_10_0
                            let w_26_0 : mxxMat3 := MxxRuntime.matrixMul w_25_0 w_19_0
                            let w_27_0 : mxxMat3 := MxxRuntime.matrixAdd w_24_0 w_26_0
                            ∃ (w_28_0 : mxxMat2),
                              scope_808.constraints_0 hashModel i_0 i_1 i_2 i_3 w_3_0 w_4_0 w_5_0 ∧
    scope_808.constraints_1 backend hashModel i_0 i_1 i_2 i_3 w_3_0 w_2_0 w_5_0 w_6_0 w_7_0 w_8_0 w_9_0 ∧
    scope_808.constraints_2 backend i_3 w_13_0 w_15_0 w_0_0 w_2_0 w_9_0 w_10_0 w_14_0 w_16_0 w_17_0 w_18_0 w_19_0 w_21_0 w_22_0 w_27_0 w_28_0 outputs

abbrev scope_1529.constraints_0 (w_1_0 : Fin 50 → mxxMat2) (w_8_0 : Fin 50 → mxxMat2) (w_4_0 : Int) (w_5_0 : mxxMat2) (w_6_0 : mxxMat2) (w_9_0 : mxxMat2) (w_10_0 : mxxMat2) (outputs : mxxMat2 × mxxMat2 × Unit) : Prop :=
  0 ≤ w_4_0 ∧
  w_4_0 < 50 ∧
  MxxRuntime.familyGetDynamic w_1_0 w_4_0 w_5_0 ∧
  0 ≤ w_4_0 ∧
  w_4_0 < 50 ∧
  MxxRuntime.familyGetDynamic w_8_0 w_4_0 w_9_0 ∧
  outputs = (w_6_0, (w_10_0, ()))

def scope_1529 (backend : MxxRuntime.BackendContext) (_ : MxxRuntime.HashModel) (params : Params) (_ : Nat) (_ : Nat) (_ : Nat) (i_3 : Nat) (inputs : mxxMat2 × mxxMat2 × (Fin 50 → mxxMat2) × (Fin 50 → mxxMat2) × Unit) (outputs : mxxMat2 × mxxMat2 × Unit) : Prop :=
  let _params := params
  let _backend := backend
  let w_0_0 : mxxMat2 := inputs.1
  let w_7_0 : mxxMat2 := inputs.2.1
  let w_1_0 : Fin 50 → mxxMat2 := inputs.2.2.1
  let w_8_0 : Fin 50 → mxxMat2 := inputs.2.2.2.1
  let w_2_0 : Int := (Int.ofNat i_3)
  let w_3_0 : Int := 2
  let w_4_0 : Int := (w_2_0 + w_3_0)
  ∃ (w_5_0 : mxxMat2),
    let w_6_0 : mxxMat2 := MxxRuntime.matrixAdd w_0_0 w_5_0
    ∃ (w_9_0 : mxxMat2),
      let w_10_0 : mxxMat2 := MxxRuntime.matrixAdd w_7_0 w_9_0
      scope_1529.constraints_0 w_1_0 w_8_0 w_4_0 w_5_0 w_6_0 w_9_0 w_10_0 outputs

abbrev scope_1305.InputType : Type :=
  mxxMat1 × mxxMat1 × mxxMat1 × mxxMat1 × ByteArray × (Fin 35200 → Int) × Int × mxxMat1 × mxxMat1 × mxxMat1 × mxxMat1 × ByteArray × (Fin 17600 → mxxMat1) × (Fin 17600 → mxxMat1) × Unit

set_option genInjectivity false in
set_option genSizeOf false in
structure scope_1305.Witness where
  w_6_0 : Int
  w_11_0 : Fin 50 → mxxMat2
  w_11_1 : Fin 50 → mxxMat2
  w_12_0 : mxxMat2
  w_13_0 : mxxMat2
  w_15_0 : mxxMat2
  w_16_0 : mxxMat2
  w_18_0 : mxxMat2
  w_18_1 : mxxMat2
  w_19_0 : mxxMat1
  w_21_0 : mxxMat1
  w_24_0 : mxxMat1
  w_26_0 : mxxMat1
  w_27_0 : mxxMat1
  w_28_0 : mxxMat1
  w_29_0 : Fin 50 → mxxMat2
  w_29_1 : Fin 50 → mxxMat2
  w_30_0 : mxxMat2
  w_31_0 : mxxMat2
  w_33_0 : mxxMat2
  w_34_0 : mxxMat2
  w_36_0 : mxxMat2
  w_36_1 : mxxMat2
  w_37_0 : mxxMat1
  w_40_0 : mxxMat1
  w_43_0 : mxxMat1
  w_46_0 : mxxMat1

abbrev scope_1305.constraints_3 (w_36_0 : mxxMat2) (w_36_1 : mxxMat2) (w_38_0 : mxxMat1) (w_40_0 : mxxMat1) (w_41_0 : mxxMat1) (w_43_0 : mxxMat1) (w_44_0 : mxxMat1) (w_46_0 : mxxMat1) (w_47_0 : mxxMat1) (outputs : mxxMat1 × mxxMat1 × mxxMat1 × mxxMat1 × Unit) : Prop :=
  25 < 50 ∧
  50 ≤ 50 ∧
  MxxRuntime.sliceMatrix w_36_0 0 1 25 50 w_40_0 ∧
  0 ≤ 0 ∧
  0 < 1 ∧
  1 ≤ 1 ∧
  0 ≤ 0 ∧
  0 < 25 ∧
  25 ≤ 50 ∧
  MxxRuntime.sliceMatrix w_36_1 0 1 0 25 w_43_0 ∧
  0 ≤ 0 ∧
  0 < 1 ∧
  1 ≤ 1 ∧
  0 ≤ 25 ∧
  25 < 50 ∧
  50 ≤ 50 ∧
  MxxRuntime.sliceMatrix w_36_1 0 1 25 50 w_46_0 ∧
  outputs = (w_38_0, (w_41_0, (w_44_0, (w_47_0, ()))))

abbrev scope_1305.constraints_2 (backend : MxxRuntime.BackendContext) (hashModel : MxxRuntime.HashModel) (params : Params) (i_0 : Nat) (i_1 : Nat) (i_2 : Nat) (w_20_0 : ByteArray) (w_18_1 : mxxMat2) (w_19_0 : mxxMat1) (w_21_0 : mxxMat1) (w_24_0 : mxxMat1) (w_26_0 : mxxMat1) (w_27_0 : mxxMat1) (w_28_0 : mxxMat1) (w_29_0 : Fin 50 → mxxMat2) (w_29_1 : Fin 50 → mxxMat2) (w_30_0 : mxxMat2) (w_31_0 : mxxMat2) (w_32_0 : mxxMat2) (w_33_0 : mxxMat2) (w_34_0 : mxxMat2) (w_35_0 : mxxMat2) (w_36_0 : mxxMat2) (w_36_1 : mxxMat2) (w_37_0 : mxxMat1) : Prop :=
  0 < 1 ∧
  1 ≤ 1 ∧
  0 ≤ 0 ∧
  0 < 25 ∧
  25 ≤ 50 ∧
  MxxRuntime.sliceMatrix w_18_1 0 1 0 25 w_27_0 ∧
  0 ≤ 0 ∧
  0 < 1 ∧
  1 ≤ 1 ∧
  0 ≤ 25 ∧
  25 < 50 ∧
  50 ≤ 50 ∧
  MxxRuntime.sliceMatrix w_18_1 0 1 25 50 w_28_0 ∧
  (50) = 50 ∧
  (∀ i : Fin 50, scope_808 backend hashModel params i_0 i_1 i_2 i (w_19_0, (w_20_0, (w_21_0, (w_24_0, (w_26_0, (w_27_0, (w_28_0, ()))))))) ((w_29_0 i), ((w_29_1 i), ()))) ∧
  MxxRuntime.familyGetStatic w_29_0 (0) w_30_0 ∧
  MxxRuntime.familyGetStatic w_29_0 (1) w_31_0 ∧
  MxxRuntime.familyGetStatic w_29_1 (0) w_33_0 ∧
  MxxRuntime.familyGetStatic w_29_1 (1) w_34_0 ∧
  0 ≤ (48) ∧
  MxxIR.IterRuns (fun (i : Nat) (current next : mxxMat2 × mxxMat2 × Unit) => scope_1529 backend hashModel params i_0 i_1 i_2 i (current.1, (current.2.1, (w_29_0, (w_29_1, ())))) next) (Int.toNat (48)) (w_32_0, (w_35_0, ())) (w_36_0, (w_36_1, ())) ∧
  0 ≤ 0 ∧
  0 < 1 ∧
  1 ≤ 1 ∧
  0 ≤ 0 ∧
  0 < 25 ∧
  25 ≤ 50 ∧
  MxxRuntime.sliceMatrix w_36_0 0 1 0 25 w_37_0 ∧
  0 ≤ 0 ∧
  0 < 1 ∧
  1 ≤ 1 ∧
  0 ≤ 25

abbrev scope_1305.constraints_1 (w_22_0 : Fin 17600 → mxxMat1) (w_25_0 : Fin 17600 → mxxMat1) (w_18_0 : mxxMat2) (w_19_0 : mxxMat1) (w_21_0 : mxxMat1) (w_23_0 : Int) (w_24_0 : mxxMat1) (w_26_0 : mxxMat1) : Prop :=
  25 ≤ 50 ∧
  MxxRuntime.sliceMatrix w_18_0 0 1 0 25 w_19_0 ∧
  0 ≤ 0 ∧
  0 < 1 ∧
  1 ≤ 1 ∧
  0 ≤ 25 ∧
  25 < 50 ∧
  50 ≤ 50 ∧
  MxxRuntime.sliceMatrix w_18_0 0 1 25 50 w_21_0 ∧
  (1100) ≠ 0 ∧
  (1100) ≠ 0 ∧
  (5) ≠ 0 ∧
  (25) ≠ 0 ∧
  (1100) ≠ 0 ∧
  (5) ≠ 0 ∧
  (25) ≠ 0 ∧
  (8800) ≠ 0 ∧
  (1100) ≠ 0 ∧
  (1100) ≠ 0 ∧
  (5) ≠ 0 ∧
  (25) ≠ 0 ∧
  (1100) ≠ 0 ∧
  (5) ≠ 0 ∧
  (25) ≠ 0 ∧
  (8800) ≠ 0 ∧
  0 ≤ w_23_0 ∧
  w_23_0 < 17600 ∧
  MxxRuntime.familyGetDynamic w_22_0 w_23_0 w_24_0 ∧
  0 ≤ w_23_0 ∧
  w_23_0 < 17600 ∧
  MxxRuntime.familyGetDynamic w_25_0 w_23_0 w_26_0 ∧
  0 ≤ 0

abbrev scope_1305.constraints_0 (backend : MxxRuntime.BackendContext) (hashModel : MxxRuntime.HashModel) (params : Params) (i_0 : Nat) (i_1 : Nat) (i_2 : Nat) (w_1_0 : ByteArray) (w_2_0 : Fin 35200 → Int) (w_7_0 : mxxMat1) (w_8_0 : mxxMat1) (w_9_0 : mxxMat1) (w_10_0 : mxxMat1) (w_5_0 : Int) (w_6_0 : Int) (w_11_0 : Fin 50 → mxxMat2) (w_11_1 : Fin 50 → mxxMat2) (w_12_0 : mxxMat2) (w_13_0 : mxxMat2) (w_14_0 : mxxMat2) (w_15_0 : mxxMat2) (w_16_0 : mxxMat2) (w_17_0 : mxxMat2) (w_18_0 : mxxMat2) (w_18_1 : mxxMat2) : Prop :=
  (1100) ≠ 0 ∧
  (1100) ≠ 0 ∧
  (5) ≠ 0 ∧
  (25) ≠ 0 ∧
  (1100) ≠ 0 ∧
  (5) ≠ 0 ∧
  (25) ≠ 0 ∧
  (8800) ≠ 0 ∧
  (1100) ≠ 0 ∧
  (1100) ≠ 0 ∧
  (5) ≠ 0 ∧
  (25) ≠ 0 ∧
  (1100) ≠ 0 ∧
  (5) ≠ 0 ∧
  (25) ≠ 0 ∧
  (8800) ≠ 0 ∧
  0 ≤ w_5_0 ∧
  w_5_0 < 35200 ∧
  MxxRuntime.familyGetDynamic w_2_0 w_5_0 w_6_0 ∧
  (50) = 50 ∧
  (∀ i : Fin 50, scope_807 backend hashModel params i_0 i_1 i_2 i (w_1_0, (w_6_0, (w_7_0, (w_8_0, (w_9_0, (w_10_0, ())))))) ((w_11_0 i), ((w_11_1 i), ()))) ∧
  MxxRuntime.familyGetStatic w_11_0 (0) w_12_0 ∧
  MxxRuntime.familyGetStatic w_11_0 (1) w_13_0 ∧
  MxxRuntime.familyGetStatic w_11_1 (0) w_15_0 ∧
  MxxRuntime.familyGetStatic w_11_1 (1) w_16_0 ∧
  0 ≤ (48) ∧
  MxxIR.IterRuns (fun (i : Nat) (current next : mxxMat2 × mxxMat2 × Unit) => scope_1528 backend hashModel params i_0 i_1 i_2 i (current.1, (current.2.1, (w_11_0, (w_11_1, ())))) next) (Int.toNat (48)) (w_14_0, (w_17_0, ())) (w_18_0, (w_18_1, ())) ∧
  0 ≤ 0 ∧
  0 < 1 ∧
  1 ≤ 1 ∧
  0 ≤ 0 ∧
  0 < 25

abbrev scope_1305.body (backend : MxxRuntime.BackendContext) (hashModel : MxxRuntime.HashModel) (params : Params) (i_0 : Nat) (i_1 : Nat) (i_2 : Nat) (inputs : (scope_1305.InputType)) (outputs : mxxMat1 × mxxMat1 × mxxMat1 × mxxMat1 × Unit) (witness : scope_1305.Witness) : Prop :=
  let _params := params
  let _backend := backend
  let w_0_0 : mxxMat1 := inputs.1
  let w_39_0 : mxxMat1 := inputs.2.1
  let w_42_0 : mxxMat1 := inputs.2.2.1
  let w_45_0 : mxxMat1 := inputs.2.2.2.1
  let w_1_0 : ByteArray := inputs.2.2.2.2.1
  let w_2_0 : Fin 35200 → Int := inputs.2.2.2.2.2.1
  let w_3_0 : Int := inputs.2.2.2.2.2.2.1
  let w_7_0 : mxxMat1 := inputs.2.2.2.2.2.2.2.1
  let w_8_0 : mxxMat1 := inputs.2.2.2.2.2.2.2.2.1
  let w_9_0 : mxxMat1 := inputs.2.2.2.2.2.2.2.2.2.1
  let w_10_0 : mxxMat1 := inputs.2.2.2.2.2.2.2.2.2.2.1
  let w_20_0 : ByteArray := inputs.2.2.2.2.2.2.2.2.2.2.2.1
  let w_22_0 : Fin 17600 → mxxMat1 := inputs.2.2.2.2.2.2.2.2.2.2.2.2.1
  let w_25_0 : Fin 17600 → mxxMat1 := inputs.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  let w_4_0 : Int := (((1 + (Int.ofNat i_2)) + (2 * (Int.fdiv ((((1000 * (Int.fdiv (8800) (1100))) + ((25 * (Int.fdiv (8800) (1100))) * (Int.fdiv ((Int.fdiv ((Int.ofNat i_1)) (5))) (25)))) + ((Int.fdiv (8800) (1100)) * (Int.fmod ((Int.fdiv ((Int.ofNat i_1)) (5))) (25))))) (8800)))) + (2 * (Int.fmod ((((1000 * (Int.fdiv (8800) (1100))) + ((25 * (Int.fdiv (8800) (1100))) * (Int.fdiv ((Int.fdiv ((Int.ofNat i_1)) (5))) (25)))) + ((Int.fdiv (8800) (1100)) * (Int.fmod ((Int.fdiv ((Int.ofNat i_1)) (5))) (25))))) (8800))))
  let w_5_0 : Int := (w_3_0 + w_4_0)
  let w_6_0 := witness.w_6_0
  let w_11_0 := witness.w_11_0
  let w_11_1 := witness.w_11_1
  let w_12_0 := witness.w_12_0
  let w_13_0 := witness.w_13_0
  let w_14_0 : mxxMat2 := MxxRuntime.matrixAdd w_12_0 w_13_0
  let w_15_0 := witness.w_15_0
  let w_16_0 := witness.w_16_0
  let w_17_0 : mxxMat2 := MxxRuntime.matrixAdd w_15_0 w_16_0
  let w_18_0 := witness.w_18_0
  let w_18_1 := witness.w_18_1
  let w_19_0 := witness.w_19_0
  let w_21_0 := witness.w_21_0
  let w_23_0 : Int := (((1 + (Int.ofNat i_2)) + (2 * (Int.fdiv ((((1000 * (Int.fdiv (8800) (1100))) + ((25 * (Int.fdiv (8800) (1100))) * (Int.fdiv ((Int.fdiv ((Int.ofNat i_1)) (5))) (25)))) + ((Int.fdiv (8800) (1100)) * (Int.fmod ((Int.fdiv ((Int.ofNat i_1)) (5))) (25))))) (8800)))) + (2 * (Int.fmod ((((1000 * (Int.fdiv (8800) (1100))) + ((25 * (Int.fdiv (8800) (1100))) * (Int.fdiv ((Int.fdiv ((Int.ofNat i_1)) (5))) (25)))) + ((Int.fdiv (8800) (1100)) * (Int.fmod ((Int.fdiv ((Int.ofNat i_1)) (5))) (25))))) (8800))))
  let w_24_0 := witness.w_24_0
  let w_26_0 := witness.w_26_0
  let w_27_0 := witness.w_27_0
  let w_28_0 := witness.w_28_0
  let w_29_0 := witness.w_29_0
  let w_29_1 := witness.w_29_1
  let w_30_0 := witness.w_30_0
  let w_31_0 := witness.w_31_0
  let w_32_0 : mxxMat2 := MxxRuntime.matrixAdd w_30_0 w_31_0
  let w_33_0 := witness.w_33_0
  let w_34_0 := witness.w_34_0
  let w_35_0 : mxxMat2 := MxxRuntime.matrixAdd w_33_0 w_34_0
  let w_36_0 := witness.w_36_0
  let w_36_1 := witness.w_36_1
  let w_37_0 := witness.w_37_0
  let w_38_0 : mxxMat1 := MxxRuntime.matrixAdd w_0_0 w_37_0
  let w_40_0 := witness.w_40_0
  let w_41_0 : mxxMat1 := MxxRuntime.matrixAdd w_39_0 w_40_0
  let w_43_0 := witness.w_43_0
  let w_44_0 : mxxMat1 := MxxRuntime.matrixAdd w_42_0 w_43_0
  let w_46_0 := witness.w_46_0
  let w_47_0 : mxxMat1 := MxxRuntime.matrixAdd w_45_0 w_46_0
  scope_1305.constraints_0 backend hashModel params i_0 i_1 i_2 w_1_0 w_2_0 w_7_0 w_8_0 w_9_0 w_10_0 w_5_0 w_6_0 w_11_0 w_11_1 w_12_0 w_13_0 w_14_0 w_15_0 w_16_0 w_17_0 w_18_0 w_18_1 ∧
    scope_1305.constraints_1 w_22_0 w_25_0 w_18_0 w_19_0 w_21_0 w_23_0 w_24_0 w_26_0 ∧
    scope_1305.constraints_2 backend hashModel params i_0 i_1 i_2 w_20_0 w_18_1 w_19_0 w_21_0 w_24_0 w_26_0 w_27_0 w_28_0 w_29_0 w_29_1 w_30_0 w_31_0 w_32_0 w_33_0 w_34_0 w_35_0 w_36_0 w_36_1 w_37_0 ∧
    scope_1305.constraints_3 w_36_0 w_36_1 w_38_0 w_40_0 w_41_0 w_43_0 w_44_0 w_46_0 w_47_0 outputs

def scope_1305 (backend : MxxRuntime.BackendContext) (hashModel : MxxRuntime.HashModel) (params : Params) (i_0 : Nat) (i_1 : Nat) (i_2 : Nat) (inputs : (scope_1305.InputType)) (outputs : mxxMat1 × mxxMat1 × mxxMat1 × mxxMat1 × Unit) : Prop :=
  ∃ witness : scope_1305.Witness,
    scope_1305.body backend hashModel params i_0 i_1 i_2 inputs outputs witness

abbrev scope_809.constraints_1 (backend : MxxRuntime.BackendContext) (i_3 : Nat) (w_12_0 : mxxMat1) (w_14_0 : mxxMat1) (w_0_0 : mxxMat2) (w_2_0 : Int) (w_13_0 : mxxMat3) (w_15_0 : mxxMat3) (w_16_0 : mxxMat3) (w_17_0 : mxxMat4) (w_18_0 : mxxMat4) (w_20_0 : mxxMat3) (w_21_0 : mxxMat2) (w_26_0 : mxxMat3) (w_27_0 : mxxMat2) (outputs : mxxMat2 × mxxMat2 × Unit) : Prop :=
  0 ≤ (Int.fmod ((Int.ofNat i_3)) (25)) ∧
  (Int.fmod ((Int.ofNat i_3)) (25)) < (1 + (Int.fmod ((Int.ofNat i_3)) (25))) ∧
  (1 + (Int.fmod ((Int.ofNat i_3)) (25))) ≤ 25 ∧
  MxxRuntime.sliceMatrix w_12_0 0 1 (Int.fmod ((Int.ofNat i_3)) (25)) (1 + (Int.fmod ((Int.ofNat i_3)) (25))) w_13_0 ∧
  0 ≤ 0 ∧
  0 < 1 ∧
  1 ≤ 1 ∧
  (25) ≠ 0 ∧
  (25) ≠ 0 ∧
  0 ≤ (Int.fmod ((Int.ofNat i_3)) (25)) ∧
  (Int.fmod ((Int.ofNat i_3)) (25)) < (1 + (Int.fmod ((Int.ofNat i_3)) (25))) ∧
  (1 + (Int.fmod ((Int.ofNat i_3)) (25))) ≤ 25 ∧
  MxxRuntime.sliceMatrix w_14_0 0 1 (Int.fmod ((Int.ofNat i_3)) (25)) (1 + (Int.fmod ((Int.ofNat i_3)) (25))) w_15_0 ∧
  0 ≤ w_2_0 ∧
  w_2_0 < 2 ∧
  2 = 2 ∧
  MxxRuntime.select w_2_0 [w_13_0, w_15_0] w_16_0 ∧
  MxxRuntime.gadgetDecomposeRuns backend 4096 25 w_16_0 w_17_0 ∧
  MxxRuntime.compactCenteredRebaseRuns 2048 w_17_0 w_18_0 ∧
  MxxRuntime.tensorRuns w_0_0 w_20_0 w_21_0 ∧
  MxxRuntime.tensorRuns w_0_0 w_26_0 w_27_0 ∧
  outputs = (w_21_0, (w_27_0, ()))

abbrev scope_809.constraints_0 (backend : MxxRuntime.BackendContext) (i_3 : Nat) (w_3_0 : mxxMat1) (w_5_0 : mxxMat1) (w_2_0 : Int) (w_4_0 : mxxMat3) (w_6_0 : mxxMat3) (w_7_0 : mxxMat3) (w_8_0 : mxxMat4) (w_9_0 : mxxMat4) : Prop :=
  0 ≤ ((Int.ofNat i_3)) ∧
  ((Int.ofNat i_3)) < 50 ∧
  (25) ≠ 0 ∧
  0 ≤ 0 ∧
  0 < 1 ∧
  1 ≤ 1 ∧
  (25) ≠ 0 ∧
  (25) ≠ 0 ∧
  0 ≤ (Int.fmod ((Int.ofNat i_3)) (25)) ∧
  (Int.fmod ((Int.ofNat i_3)) (25)) < (1 + (Int.fmod ((Int.ofNat i_3)) (25))) ∧
  (1 + (Int.fmod ((Int.ofNat i_3)) (25))) ≤ 25 ∧
  MxxRuntime.sliceMatrix w_3_0 0 1 (Int.fmod ((Int.ofNat i_3)) (25)) (1 + (Int.fmod ((Int.ofNat i_3)) (25))) w_4_0 ∧
  0 ≤ 0 ∧
  0 < 1 ∧
  1 ≤ 1 ∧
  (25) ≠ 0 ∧
  (25) ≠ 0 ∧
  0 ≤ (Int.fmod ((Int.ofNat i_3)) (25)) ∧
  (Int.fmod ((Int.ofNat i_3)) (25)) < (1 + (Int.fmod ((Int.ofNat i_3)) (25))) ∧
  (1 + (Int.fmod ((Int.ofNat i_3)) (25))) ≤ 25 ∧
  MxxRuntime.sliceMatrix w_5_0 0 1 (Int.fmod ((Int.ofNat i_3)) (25)) (1 + (Int.fmod ((Int.ofNat i_3)) (25))) w_6_0 ∧
  0 ≤ w_2_0 ∧
  w_2_0 < 2 ∧
  2 = 2 ∧
  MxxRuntime.select w_2_0 [w_4_0, w_6_0] w_7_0 ∧
  MxxRuntime.gadgetDecomposeRuns backend 4096 25 w_7_0 w_8_0 ∧
  MxxRuntime.compactCenteredRebaseRuns 2048 w_8_0 w_9_0 ∧
  0 ≤ 0 ∧
  0 < 1 ∧
  1 ≤ 1 ∧
  (25) ≠ 0 ∧
  (25) ≠ 0

def scope_809 (backend : MxxRuntime.BackendContext) (_ : MxxRuntime.HashModel) (params : Params) (_ : Nat) (_ : Nat) (_ : Nat) (i_3 : Nat) (inputs : mxxMat1 × mxxMat1 × mxxMat1 × mxxMat1 × mxxMat1 × mxxMat1 × mxxMat1 × mxxMat1 × Unit) (outputs : mxxMat2 × mxxMat2 × Unit) : Prop :=
  let _params := params
  let _backend := backend
  let w_1_0 : mxxMat1 := inputs.1
  let w_3_0 : mxxMat1 := inputs.2.1
  let w_5_0 : mxxMat1 := inputs.2.2.1
  let w_11_0 : mxxMat1 := inputs.2.2.2.1
  let w_12_0 : mxxMat1 := inputs.2.2.2.2.1
  let w_14_0 : mxxMat1 := inputs.2.2.2.2.2.1
  let w_22_0 : mxxMat1 := inputs.2.2.2.2.2.2.1
  let w_24_0 : mxxMat1 := inputs.2.2.2.2.2.2.2.1
  let w_0_0 : mxxMat2 := (MxxRuntime.unitRow ((Int.ofNat i_3)) : mxxMat2)
  let w_2_0 : Int := (Int.fdiv ((Int.ofNat i_3)) (25))
  ∃ (w_4_0 : mxxMat3),
    ∃ (w_6_0 : mxxMat3),
      ∃ (w_7_0 : mxxMat3),
        ∃ (w_8_0 : mxxMat4),
          ∃ (w_9_0 : mxxMat4),
            let w_10_0 : mxxMat3 := MxxRuntime.matrixMul w_1_0 w_9_0
            ∃ (w_13_0 : mxxMat3),
              ∃ (w_15_0 : mxxMat3),
                ∃ (w_16_0 : mxxMat3),
                  ∃ (w_17_0 : mxxMat4),
                    ∃ (w_18_0 : mxxMat4),
                      let w_19_0 : mxxMat3 := MxxRuntime.matrixMul w_11_0 w_18_0
                      let w_20_0 : mxxMat3 := MxxRuntime.matrixAdd w_10_0 w_19_0
                      ∃ (w_21_0 : mxxMat2),
                        let w_23_0 : mxxMat3 := MxxRuntime.matrixMul w_22_0 w_9_0
                        let w_25_0 : mxxMat3 := MxxRuntime.matrixMul w_24_0 w_18_0
                        let w_26_0 : mxxMat3 := MxxRuntime.matrixAdd w_23_0 w_25_0
                        ∃ (w_27_0 : mxxMat2),
                          scope_809.constraints_0 backend i_3 w_3_0 w_5_0 w_2_0 w_4_0 w_6_0 w_7_0 w_8_0 w_9_0 ∧
    scope_809.constraints_1 backend i_3 w_12_0 w_14_0 w_0_0 w_2_0 w_13_0 w_15_0 w_16_0 w_17_0 w_18_0 w_20_0 w_21_0 w_26_0 w_27_0 outputs

abbrev scope_1530.constraints_0 (w_1_0 : Fin 50 → mxxMat2) (w_8_0 : Fin 50 → mxxMat2) (w_4_0 : Int) (w_5_0 : mxxMat2) (w_6_0 : mxxMat2) (w_9_0 : mxxMat2) (w_10_0 : mxxMat2) (outputs : mxxMat2 × mxxMat2 × Unit) : Prop :=
  0 ≤ w_4_0 ∧
  w_4_0 < 50 ∧
  MxxRuntime.familyGetDynamic w_1_0 w_4_0 w_5_0 ∧
  0 ≤ w_4_0 ∧
  w_4_0 < 50 ∧
  MxxRuntime.familyGetDynamic w_8_0 w_4_0 w_9_0 ∧
  outputs = (w_6_0, (w_10_0, ()))

def scope_1530 (backend : MxxRuntime.BackendContext) (_ : MxxRuntime.HashModel) (params : Params) (_ : Nat) (_ : Nat) (_ : Nat) (i_3 : Nat) (inputs : mxxMat2 × mxxMat2 × (Fin 50 → mxxMat2) × (Fin 50 → mxxMat2) × Unit) (outputs : mxxMat2 × mxxMat2 × Unit) : Prop :=
  let _params := params
  let _backend := backend
  let w_0_0 : mxxMat2 := inputs.1
  let w_7_0 : mxxMat2 := inputs.2.1
  let w_1_0 : Fin 50 → mxxMat2 := inputs.2.2.1
  let w_8_0 : Fin 50 → mxxMat2 := inputs.2.2.2.1
  let w_2_0 : Int := (Int.ofNat i_3)
  let w_3_0 : Int := 2
  let w_4_0 : Int := (w_2_0 + w_3_0)
  ∃ (w_5_0 : mxxMat2),
    let w_6_0 : mxxMat2 := MxxRuntime.matrixAdd w_0_0 w_5_0
    ∃ (w_9_0 : mxxMat2),
      let w_10_0 : mxxMat2 := MxxRuntime.matrixAdd w_7_0 w_9_0
      scope_1530.constraints_0 w_1_0 w_8_0 w_4_0 w_5_0 w_6_0 w_9_0 w_10_0 outputs

abbrev scope_810.constraints_1 (backend : MxxRuntime.BackendContext) (hashModel : MxxRuntime.HashModel) (i_0 : Nat) (i_3 : Nat) (w_1_0 : ByteArray) (w_2_0 : Int) (w_14_0 : mxxMat1) (w_16_0 : mxxMat1) (w_0_0 : mxxMat2) (w_4_0 : Int) (w_15_0 : mxxMat3) (w_17_0 : mxxMat3) (w_18_0 : mxxMat3) (w_19_0 : mxxMat4) (w_20_0 : mxxMat4) (w_22_0 : mxxMat3) (w_23_0 : mxxMat2) (w_24_0 : mxxMat1) (w_26_0 : mxxMat1) (w_28_0 : mxxMat3) (w_29_0 : mxxMat2) (outputs : mxxMat2 × mxxMat2 × Unit) : Prop :=
  0 < 1 ∧
  1 ≤ 1 ∧
  (25) ≠ 0 ∧
  (25) ≠ 0 ∧
  0 ≤ (Int.fmod ((Int.ofNat i_3)) (25)) ∧
  (Int.fmod ((Int.ofNat i_3)) (25)) < (1 + (Int.fmod ((Int.ofNat i_3)) (25))) ∧
  (1 + (Int.fmod ((Int.ofNat i_3)) (25))) ≤ 25 ∧
  MxxRuntime.sliceMatrix w_14_0 0 1 (Int.fmod ((Int.ofNat i_3)) (25)) (1 + (Int.fmod ((Int.ofNat i_3)) (25))) w_15_0 ∧
  0 ≤ 0 ∧
  0 < 1 ∧
  1 ≤ 1 ∧
  (25) ≠ 0 ∧
  (25) ≠ 0 ∧
  0 ≤ (Int.fmod ((Int.ofNat i_3)) (25)) ∧
  (Int.fmod ((Int.ofNat i_3)) (25)) < (1 + (Int.fmod ((Int.ofNat i_3)) (25))) ∧
  (1 + (Int.fmod ((Int.ofNat i_3)) (25))) ≤ 25 ∧
  MxxRuntime.sliceMatrix w_16_0 0 1 (Int.fmod ((Int.ofNat i_3)) (25)) (1 + (Int.fmod ((Int.ofNat i_3)) (25))) w_17_0 ∧
  0 ≤ w_4_0 ∧
  w_4_0 < 2 ∧
  2 = 2 ∧
  MxxRuntime.select w_4_0 [w_15_0, w_17_0] w_18_0 ∧
  MxxRuntime.gadgetDecomposeRuns backend 4096 25 w_18_0 w_19_0 ∧
  MxxRuntime.compactCenteredRebaseRuns 2048 w_19_0 w_20_0 ∧
  MxxRuntime.tensorRuns w_0_0 w_22_0 w_23_0 ∧
  (2) ≠ 0 ∧
  MxxRuntime.hashSample (hashModel) ([114, 110, 115, 45, 98, 103, 103, 47, 114, 111, 111, 116, 45, 108, 117, 116, 45, 97]) ([.integer w_2_0, .bytes [100, 111, 109, 97, 105, 110], .u64Le ((Int.fdiv ((Int.ofNat i_0)) (2))), .bytes [99, 111, 109, 112, 111, 110, 101, 110, 116], .u64Le (2)]) (w_1_0) w_24_0 ∧
  (2) ≠ 0 ∧
  MxxRuntime.hashSample (hashModel) ([114, 110, 115, 45, 98, 103, 103, 47, 114, 111, 111, 116, 45, 108, 117, 116, 45, 97]) ([.integer w_2_0, .bytes [100, 111, 109, 97, 105, 110], .u64Le ((Int.fdiv ((Int.ofNat i_0)) (2))), .bytes [99, 111, 109, 112, 111, 110, 101, 110, 116], .u64Le (3)]) (w_1_0) w_26_0 ∧
  MxxRuntime.tensorRuns w_0_0 w_28_0 w_29_0 ∧
  outputs = (w_23_0, (w_29_0, ()))

abbrev scope_810.constraints_0 (backend : MxxRuntime.BackendContext) (hashModel : MxxRuntime.HashModel) (i_0 : Nat) (i_3 : Nat) (w_1_0 : ByteArray) (w_2_0 : Int) (w_5_0 : mxxMat1) (w_7_0 : mxxMat1) (w_3_0 : mxxMat1) (w_4_0 : Int) (w_6_0 : mxxMat3) (w_8_0 : mxxMat3) (w_9_0 : mxxMat3) (w_10_0 : mxxMat4) (w_11_0 : mxxMat4) (w_13_0 : mxxMat1) : Prop :=
  0 ≤ ((Int.ofNat i_3)) ∧
  ((Int.ofNat i_3)) < 50 ∧
  (2) ≠ 0 ∧
  MxxRuntime.hashSample (hashModel) ([114, 110, 115, 45, 98, 103, 103, 47, 114, 111, 111, 116, 45, 108, 117, 116, 45, 97]) ([.integer w_2_0, .bytes [100, 111, 109, 97, 105, 110], .u64Le ((Int.fdiv ((Int.ofNat i_0)) (2))), .bytes [99, 111, 109, 112, 111, 110, 101, 110, 116], .u64Le (0)]) (w_1_0) w_3_0 ∧
  (25) ≠ 0 ∧
  0 ≤ 0 ∧
  0 < 1 ∧
  1 ≤ 1 ∧
  (25) ≠ 0 ∧
  (25) ≠ 0 ∧
  0 ≤ (Int.fmod ((Int.ofNat i_3)) (25)) ∧
  (Int.fmod ((Int.ofNat i_3)) (25)) < (1 + (Int.fmod ((Int.ofNat i_3)) (25))) ∧
  (1 + (Int.fmod ((Int.ofNat i_3)) (25))) ≤ 25 ∧
  MxxRuntime.sliceMatrix w_5_0 0 1 (Int.fmod ((Int.ofNat i_3)) (25)) (1 + (Int.fmod ((Int.ofNat i_3)) (25))) w_6_0 ∧
  0 ≤ 0 ∧
  0 < 1 ∧
  1 ≤ 1 ∧
  (25) ≠ 0 ∧
  (25) ≠ 0 ∧
  0 ≤ (Int.fmod ((Int.ofNat i_3)) (25)) ∧
  (Int.fmod ((Int.ofNat i_3)) (25)) < (1 + (Int.fmod ((Int.ofNat i_3)) (25))) ∧
  (1 + (Int.fmod ((Int.ofNat i_3)) (25))) ≤ 25 ∧
  MxxRuntime.sliceMatrix w_7_0 0 1 (Int.fmod ((Int.ofNat i_3)) (25)) (1 + (Int.fmod ((Int.ofNat i_3)) (25))) w_8_0 ∧
  0 ≤ w_4_0 ∧
  w_4_0 < 2 ∧
  2 = 2 ∧
  MxxRuntime.select w_4_0 [w_6_0, w_8_0] w_9_0 ∧
  MxxRuntime.gadgetDecomposeRuns backend 4096 25 w_9_0 w_10_0 ∧
  MxxRuntime.compactCenteredRebaseRuns 2048 w_10_0 w_11_0 ∧
  (2) ≠ 0 ∧
  MxxRuntime.hashSample (hashModel) ([114, 110, 115, 45, 98, 103, 103, 47, 114, 111, 111, 116, 45, 108, 117, 116, 45, 97]) ([.integer w_2_0, .bytes [100, 111, 109, 97, 105, 110], .u64Le ((Int.fdiv ((Int.ofNat i_0)) (2))), .bytes [99, 111, 109, 112, 111, 110, 101, 110, 116], .u64Le (1)]) (w_1_0) w_13_0 ∧
  0 ≤ 0

def scope_810 (backend : MxxRuntime.BackendContext) (hashModel : MxxRuntime.HashModel) (params : Params) (i_0 : Nat) (_ : Nat) (_ : Nat) (i_3 : Nat) (inputs : ByteArray × Int × mxxMat1 × mxxMat1 × mxxMat1 × mxxMat1 × Unit) (outputs : mxxMat2 × mxxMat2 × Unit) : Prop :=
  let _params := params
  let _backend := backend
  let w_1_0 : ByteArray := inputs.1
  let w_2_0 : Int := inputs.2.1
  let w_5_0 : mxxMat1 := inputs.2.2.1
  let w_7_0 : mxxMat1 := inputs.2.2.2.1
  let w_14_0 : mxxMat1 := inputs.2.2.2.2.1
  let w_16_0 : mxxMat1 := inputs.2.2.2.2.2.1
  let w_0_0 : mxxMat2 := (MxxRuntime.unitRow ((Int.ofNat i_3)) : mxxMat2)
  ∃ (w_3_0 : mxxMat1),
    let w_4_0 : Int := (Int.fdiv ((Int.ofNat i_3)) (25))
    ∃ (w_6_0 : mxxMat3),
      ∃ (w_8_0 : mxxMat3),
        ∃ (w_9_0 : mxxMat3),
          ∃ (w_10_0 : mxxMat4),
            ∃ (w_11_0 : mxxMat4),
              let w_12_0 : mxxMat3 := MxxRuntime.matrixMul w_3_0 w_11_0
              ∃ (w_13_0 : mxxMat1),
                ∃ (w_15_0 : mxxMat3),
                  ∃ (w_17_0 : mxxMat3),
                    ∃ (w_18_0 : mxxMat3),
                      ∃ (w_19_0 : mxxMat4),
                        ∃ (w_20_0 : mxxMat4),
                          let w_21_0 : mxxMat3 := MxxRuntime.matrixMul w_13_0 w_20_0
                          let w_22_0 : mxxMat3 := MxxRuntime.matrixAdd w_12_0 w_21_0
                          ∃ (w_23_0 : mxxMat2),
                            ∃ (w_24_0 : mxxMat1),
                              let w_25_0 : mxxMat3 := MxxRuntime.matrixMul w_24_0 w_11_0
                              ∃ (w_26_0 : mxxMat1),
                                let w_27_0 : mxxMat3 := MxxRuntime.matrixMul w_26_0 w_20_0
                                let w_28_0 : mxxMat3 := MxxRuntime.matrixAdd w_25_0 w_27_0
                                ∃ (w_29_0 : mxxMat2),
                                  scope_810.constraints_0 backend hashModel i_0 i_3 w_1_0 w_2_0 w_5_0 w_7_0 w_3_0 w_4_0 w_6_0 w_8_0 w_9_0 w_10_0 w_11_0 w_13_0 ∧
    scope_810.constraints_1 backend hashModel i_0 i_3 w_1_0 w_2_0 w_14_0 w_16_0 w_0_0 w_4_0 w_15_0 w_17_0 w_18_0 w_19_0 w_20_0 w_22_0 w_23_0 w_24_0 w_26_0 w_28_0 w_29_0 outputs

abbrev scope_1531.constraints_0 (w_1_0 : Fin 50 → mxxMat2) (w_8_0 : Fin 50 → mxxMat2) (w_4_0 : Int) (w_5_0 : mxxMat2) (w_6_0 : mxxMat2) (w_9_0 : mxxMat2) (w_10_0 : mxxMat2) (outputs : mxxMat2 × mxxMat2 × Unit) : Prop :=
  0 ≤ w_4_0 ∧
  w_4_0 < 50 ∧
  MxxRuntime.familyGetDynamic w_1_0 w_4_0 w_5_0 ∧
  0 ≤ w_4_0 ∧
  w_4_0 < 50 ∧
  MxxRuntime.familyGetDynamic w_8_0 w_4_0 w_9_0 ∧
  outputs = (w_6_0, (w_10_0, ()))

def scope_1531 (backend : MxxRuntime.BackendContext) (_ : MxxRuntime.HashModel) (params : Params) (_ : Nat) (_ : Nat) (_ : Nat) (i_3 : Nat) (inputs : mxxMat2 × mxxMat2 × (Fin 50 → mxxMat2) × (Fin 50 → mxxMat2) × Unit) (outputs : mxxMat2 × mxxMat2 × Unit) : Prop :=
  let _params := params
  let _backend := backend
  let w_0_0 : mxxMat2 := inputs.1
  let w_7_0 : mxxMat2 := inputs.2.1
  let w_1_0 : Fin 50 → mxxMat2 := inputs.2.2.1
  let w_8_0 : Fin 50 → mxxMat2 := inputs.2.2.2.1
  let w_2_0 : Int := (Int.ofNat i_3)
  let w_3_0 : Int := 2
  let w_4_0 : Int := (w_2_0 + w_3_0)
  ∃ (w_5_0 : mxxMat2),
    let w_6_0 : mxxMat2 := MxxRuntime.matrixAdd w_0_0 w_5_0
    ∃ (w_9_0 : mxxMat2),
      let w_10_0 : mxxMat2 := MxxRuntime.matrixAdd w_7_0 w_9_0
      scope_1531.constraints_0 w_1_0 w_8_0 w_4_0 w_5_0 w_6_0 w_9_0 w_10_0 outputs

abbrev scope_1306.InputType : Type :=
  mxxMat1 × mxxMat1 × mxxMat1 × mxxMat1 × ByteArray × mxxMat1 × (Fin 8 → mxxMat1) × (Fin 8 → mxxMat1) × mxxMat1 × (Fin 8 → mxxMat1) × (Fin 8 → mxxMat1) × mxxMat1 × mxxMat1 × Unit

set_option genInjectivity false in
set_option genSizeOf false in
structure scope_1306.Witness where
  w_4_0 : mxxMat1
  w_7_0 : mxxMat1
  w_9_0 : mxxMat1
  w_11_0 : mxxMat1
  w_13_0 : mxxMat1
  w_15_0 : mxxMat1
  w_17_0 : mxxMat1
  w_19_0 : mxxMat1
  w_20_0 : Fin 50 → mxxMat2
  w_20_1 : Fin 50 → mxxMat2
  w_21_0 : mxxMat2
  w_22_0 : mxxMat2
  w_24_0 : mxxMat2
  w_25_0 : mxxMat2
  w_27_0 : mxxMat2
  w_27_1 : mxxMat2
  w_28_0 : mxxMat1
  w_29_0 : mxxMat1
  w_30_0 : mxxMat1
  w_31_0 : mxxMat1
  w_32_0 : Fin 50 → mxxMat2
  w_32_1 : Fin 50 → mxxMat2
  w_33_0 : mxxMat2
  w_34_0 : mxxMat2
  w_36_0 : mxxMat2
  w_37_0 : mxxMat2
  w_39_0 : mxxMat2
  w_39_1 : mxxMat2
  w_40_0 : mxxMat1
  w_43_0 : mxxMat1
  w_46_0 : mxxMat1
  w_49_0 : mxxMat1

abbrev scope_1306.constraints_3 (w_39_1 : mxxMat2) (w_41_0 : mxxMat1) (w_44_0 : mxxMat1) (w_47_0 : mxxMat1) (w_49_0 : mxxMat1) (w_50_0 : mxxMat1) (outputs : mxxMat1 × mxxMat1 × mxxMat1 × mxxMat1 × Unit) : Prop :=
  50 ≤ 50 ∧
  MxxRuntime.sliceMatrix w_39_1 0 1 25 50 w_49_0 ∧
  outputs = (w_41_0, (w_44_0, (w_47_0, (w_50_0, ()))))

abbrev scope_1306.constraints_2 (backend : MxxRuntime.BackendContext) (hashModel : MxxRuntime.HashModel) (params : Params) (i_0 : Nat) (i_1 : Nat) (i_2 : Nat) (w_32_0 : Fin 50 → mxxMat2) (w_32_1 : Fin 50 → mxxMat2) (w_33_0 : mxxMat2) (w_34_0 : mxxMat2) (w_35_0 : mxxMat2) (w_36_0 : mxxMat2) (w_37_0 : mxxMat2) (w_38_0 : mxxMat2) (w_39_0 : mxxMat2) (w_39_1 : mxxMat2) (w_40_0 : mxxMat1) (w_43_0 : mxxMat1) (w_46_0 : mxxMat1) : Prop :=
  MxxRuntime.familyGetStatic w_32_0 (0) w_33_0 ∧
  MxxRuntime.familyGetStatic w_32_0 (1) w_34_0 ∧
  MxxRuntime.familyGetStatic w_32_1 (0) w_36_0 ∧
  MxxRuntime.familyGetStatic w_32_1 (1) w_37_0 ∧
  0 ≤ (48) ∧
  MxxIR.IterRuns (fun (i : Nat) (current next : mxxMat2 × mxxMat2 × Unit) => scope_1531 backend hashModel params i_0 i_1 i_2 i (current.1, (current.2.1, (w_32_0, (w_32_1, ())))) next) (Int.toNat (48)) (w_35_0, (w_38_0, ())) (w_39_0, (w_39_1, ())) ∧
  0 ≤ 0 ∧
  0 < 1 ∧
  1 ≤ 1 ∧
  0 ≤ 0 ∧
  0 < 25 ∧
  25 ≤ 50 ∧
  MxxRuntime.sliceMatrix w_39_0 0 1 0 25 w_40_0 ∧
  0 ≤ 0 ∧
  0 < 1 ∧
  1 ≤ 1 ∧
  0 ≤ 25 ∧
  25 < 50 ∧
  50 ≤ 50 ∧
  MxxRuntime.sliceMatrix w_39_0 0 1 25 50 w_43_0 ∧
  0 ≤ 0 ∧
  0 < 1 ∧
  1 ≤ 1 ∧
  0 ≤ 0 ∧
  0 < 25 ∧
  25 ≤ 50 ∧
  MxxRuntime.sliceMatrix w_39_1 0 1 0 25 w_46_0 ∧
  0 ≤ 0 ∧
  0 < 1 ∧
  1 ≤ 1 ∧
  0 ≤ 25 ∧
  25 < 50

abbrev scope_1306.constraints_1 (backend : MxxRuntime.BackendContext) (hashModel : MxxRuntime.HashModel) (params : Params) (i_0 : Nat) (i_1 : Nat) (i_2 : Nat) (w_1_0 : ByteArray) (w_2_0 : Int) (w_20_0 : Fin 50 → mxxMat2) (w_20_1 : Fin 50 → mxxMat2) (w_23_0 : mxxMat2) (w_26_0 : mxxMat2) (w_27_0 : mxxMat2) (w_27_1 : mxxMat2) (w_28_0 : mxxMat1) (w_29_0 : mxxMat1) (w_30_0 : mxxMat1) (w_31_0 : mxxMat1) (w_32_0 : Fin 50 → mxxMat2) (w_32_1 : Fin 50 → mxxMat2) : Prop :=
  0 ≤ (48) ∧
  MxxIR.IterRuns (fun (i : Nat) (current next : mxxMat2 × mxxMat2 × Unit) => scope_1530 backend hashModel params i_0 i_1 i_2 i (current.1, (current.2.1, (w_20_0, (w_20_1, ())))) next) (Int.toNat (48)) (w_23_0, (w_26_0, ())) (w_27_0, (w_27_1, ())) ∧
  0 ≤ 0 ∧
  0 < 1 ∧
  1 ≤ 1 ∧
  0 ≤ 0 ∧
  0 < 25 ∧
  25 ≤ 50 ∧
  MxxRuntime.sliceMatrix w_27_0 0 1 0 25 w_28_0 ∧
  0 ≤ 0 ∧
  0 < 1 ∧
  1 ≤ 1 ∧
  0 ≤ 25 ∧
  25 < 50 ∧
  50 ≤ 50 ∧
  MxxRuntime.sliceMatrix w_27_0 0 1 25 50 w_29_0 ∧
  0 ≤ 0 ∧
  0 < 1 ∧
  1 ≤ 1 ∧
  0 ≤ 0 ∧
  0 < 25 ∧
  25 ≤ 50 ∧
  MxxRuntime.sliceMatrix w_27_1 0 1 0 25 w_30_0 ∧
  0 ≤ 0 ∧
  0 < 1 ∧
  1 ≤ 1 ∧
  0 ≤ 25 ∧
  25 < 50 ∧
  50 ≤ 50 ∧
  MxxRuntime.sliceMatrix w_27_1 0 1 25 50 w_31_0 ∧
  (50) = 50 ∧
  (∀ i : Fin 50, scope_810 backend hashModel params i_0 i_1 i_2 i (w_1_0, (w_2_0, (w_28_0, (w_29_0, (w_30_0, (w_31_0, ())))))) ((w_32_0 i), ((w_32_1 i), ())))

abbrev scope_1306.constraints_0 (backend : MxxRuntime.BackendContext) (hashModel : MxxRuntime.HashModel) (params : Params) (i_0 : Nat) (i_1 : Nat) (i_2 : Nat) (w_3_0 : mxxMat1) (w_5_0 : Fin 8 → mxxMat1) (w_8_0 : Fin 8 → mxxMat1) (w_10_0 : mxxMat1) (w_12_0 : Fin 8 → mxxMat1) (w_14_0 : Fin 8 → mxxMat1) (w_16_0 : mxxMat1) (w_18_0 : mxxMat1) (w_4_0 : mxxMat1) (w_6_0 : Int) (w_7_0 : mxxMat1) (w_9_0 : mxxMat1) (w_11_0 : mxxMat1) (w_13_0 : mxxMat1) (w_15_0 : mxxMat1) (w_17_0 : mxxMat1) (w_19_0 : mxxMat1) (w_20_0 : Fin 50 → mxxMat2) (w_20_1 : Fin 50 → mxxMat2) (w_21_0 : mxxMat2) (w_22_0 : mxxMat2) (w_24_0 : mxxMat2) (w_25_0 : mxxMat2) : Prop :=
  0 ≤ ((Int.ofNat i_2)) ∧
  ((Int.ofNat i_2)) < 8 ∧
  0 ≤ ((Int.ofNat i_2)) ∧
  ((Int.ofNat i_2)) < 8 ∧
  MxxRuntime.ringAutomorphismRuns ((MxxIR.selectInt ((Int.ofNat i_2)) [(1), (3), (5), (7), (9), (11), (13), (15)])) w_3_0 w_4_0 ∧
  0 ≤ w_6_0 ∧
  w_6_0 < 8 ∧
  MxxRuntime.familyGetDynamic w_5_0 w_6_0 w_7_0 ∧
  0 ≤ w_6_0 ∧
  w_6_0 < 8 ∧
  MxxRuntime.familyGetDynamic w_8_0 w_6_0 w_9_0 ∧
  0 ≤ ((Int.ofNat i_2)) ∧
  ((Int.ofNat i_2)) < 8 ∧
  MxxRuntime.ringAutomorphismRuns ((MxxIR.selectInt ((Int.ofNat i_2)) [(1), (3), (5), (7), (9), (11), (13), (15)])) w_10_0 w_11_0 ∧
  0 ≤ w_6_0 ∧
  w_6_0 < 8 ∧
  MxxRuntime.familyGetDynamic w_12_0 w_6_0 w_13_0 ∧
  0 ≤ w_6_0 ∧
  w_6_0 < 8 ∧
  MxxRuntime.familyGetDynamic w_14_0 w_6_0 w_15_0 ∧
  0 ≤ ((Int.ofNat i_2)) ∧
  ((Int.ofNat i_2)) < 8 ∧
  MxxRuntime.ringAutomorphismRuns ((MxxIR.selectInt ((Int.ofNat i_2)) [(1), (3), (5), (7), (9), (11), (13), (15)])) w_16_0 w_17_0 ∧
  0 ≤ ((Int.ofNat i_2)) ∧
  ((Int.ofNat i_2)) < 8 ∧
  MxxRuntime.ringAutomorphismRuns ((MxxIR.selectInt ((Int.ofNat i_2)) [(1), (3), (5), (7), (9), (11), (13), (15)])) w_18_0 w_19_0 ∧
  (50) = 50 ∧
  (∀ i : Fin 50, scope_809 backend hashModel params i_0 i_1 i_2 i (w_4_0, (w_7_0, (w_9_0, (w_11_0, (w_13_0, (w_15_0, (w_17_0, (w_19_0, ())))))))) ((w_20_0 i), ((w_20_1 i), ()))) ∧
  MxxRuntime.familyGetStatic w_20_0 (0) w_21_0 ∧
  MxxRuntime.familyGetStatic w_20_0 (1) w_22_0 ∧
  MxxRuntime.familyGetStatic w_20_1 (0) w_24_0 ∧
  MxxRuntime.familyGetStatic w_20_1 (1) w_25_0

abbrev scope_1306.body (backend : MxxRuntime.BackendContext) (hashModel : MxxRuntime.HashModel) (params : Params) (i_0 : Nat) (i_1 : Nat) (i_2 : Nat) (inputs : (scope_1306.InputType)) (outputs : mxxMat1 × mxxMat1 × mxxMat1 × mxxMat1 × Unit) (witness : scope_1306.Witness) : Prop :=
  let _params := params
  let _backend := backend
  let w_0_0 : mxxMat1 := inputs.1
  let w_42_0 : mxxMat1 := inputs.2.1
  let w_45_0 : mxxMat1 := inputs.2.2.1
  let w_48_0 : mxxMat1 := inputs.2.2.2.1
  let w_1_0 : ByteArray := inputs.2.2.2.2.1
  let w_3_0 : mxxMat1 := inputs.2.2.2.2.2.1
  let w_5_0 : Fin 8 → mxxMat1 := inputs.2.2.2.2.2.2.1
  let w_8_0 : Fin 8 → mxxMat1 := inputs.2.2.2.2.2.2.2.1
  let w_10_0 : mxxMat1 := inputs.2.2.2.2.2.2.2.2.1
  let w_12_0 : Fin 8 → mxxMat1 := inputs.2.2.2.2.2.2.2.2.2.1
  let w_14_0 : Fin 8 → mxxMat1 := inputs.2.2.2.2.2.2.2.2.2.2.1
  let w_16_0 : mxxMat1 := inputs.2.2.2.2.2.2.2.2.2.2.2.1
  let w_18_0 : mxxMat1 := inputs.2.2.2.2.2.2.2.2.2.2.2.2.1
  let w_2_0 : Int := (MxxIR.selectInt ((Int.ofNat i_2)) [(1), (3), (5), (7), (9), (11), (13), (15)])
  let w_4_0 := witness.w_4_0
  let w_6_0 : Int := (Int.ofNat i_2)
  let w_7_0 := witness.w_7_0
  let w_9_0 := witness.w_9_0
  let w_11_0 := witness.w_11_0
  let w_13_0 := witness.w_13_0
  let w_15_0 := witness.w_15_0
  let w_17_0 := witness.w_17_0
  let w_19_0 := witness.w_19_0
  let w_20_0 := witness.w_20_0
  let w_20_1 := witness.w_20_1
  let w_21_0 := witness.w_21_0
  let w_22_0 := witness.w_22_0
  let w_23_0 : mxxMat2 := MxxRuntime.matrixAdd w_21_0 w_22_0
  let w_24_0 := witness.w_24_0
  let w_25_0 := witness.w_25_0
  let w_26_0 : mxxMat2 := MxxRuntime.matrixAdd w_24_0 w_25_0
  let w_27_0 := witness.w_27_0
  let w_27_1 := witness.w_27_1
  let w_28_0 := witness.w_28_0
  let w_29_0 := witness.w_29_0
  let w_30_0 := witness.w_30_0
  let w_31_0 := witness.w_31_0
  let w_32_0 := witness.w_32_0
  let w_32_1 := witness.w_32_1
  let w_33_0 := witness.w_33_0
  let w_34_0 := witness.w_34_0
  let w_35_0 : mxxMat2 := MxxRuntime.matrixAdd w_33_0 w_34_0
  let w_36_0 := witness.w_36_0
  let w_37_0 := witness.w_37_0
  let w_38_0 : mxxMat2 := MxxRuntime.matrixAdd w_36_0 w_37_0
  let w_39_0 := witness.w_39_0
  let w_39_1 := witness.w_39_1
  let w_40_0 := witness.w_40_0
  let w_41_0 : mxxMat1 := MxxRuntime.matrixAdd w_0_0 w_40_0
  let w_43_0 := witness.w_43_0
  let w_44_0 : mxxMat1 := MxxRuntime.matrixAdd w_42_0 w_43_0
  let w_46_0 := witness.w_46_0
  let w_47_0 : mxxMat1 := MxxRuntime.matrixAdd w_45_0 w_46_0
  let w_49_0 := witness.w_49_0
  let w_50_0 : mxxMat1 := MxxRuntime.matrixAdd w_48_0 w_49_0
  scope_1306.constraints_0 backend hashModel params i_0 i_1 i_2 w_3_0 w_5_0 w_8_0 w_10_0 w_12_0 w_14_0 w_16_0 w_18_0 w_4_0 w_6_0 w_7_0 w_9_0 w_11_0 w_13_0 w_15_0 w_17_0 w_19_0 w_20_0 w_20_1 w_21_0 w_22_0 w_24_0 w_25_0 ∧
    scope_1306.constraints_1 backend hashModel params i_0 i_1 i_2 w_1_0 w_2_0 w_20_0 w_20_1 w_23_0 w_26_0 w_27_0 w_27_1 w_28_0 w_29_0 w_30_0 w_31_0 w_32_0 w_32_1 ∧
    scope_1306.constraints_2 backend hashModel params i_0 i_1 i_2 w_32_0 w_32_1 w_33_0 w_34_0 w_35_0 w_36_0 w_37_0 w_38_0 w_39_0 w_39_1 w_40_0 w_43_0 w_46_0 ∧
    scope_1306.constraints_3 w_39_1 w_41_0 w_44_0 w_47_0 w_49_0 w_50_0 outputs

def scope_1306 (backend : MxxRuntime.BackendContext) (hashModel : MxxRuntime.HashModel) (params : Params) (i_0 : Nat) (i_1 : Nat) (i_2 : Nat) (inputs : (scope_1306.InputType)) (outputs : mxxMat1 × mxxMat1 × mxxMat1 × mxxMat1 × Unit) : Prop :=
  ∃ witness : scope_1306.Witness,
    scope_1306.body backend hashModel params i_0 i_1 i_2 inputs outputs witness

abbrev scope_811.constraints_1 (backend : MxxRuntime.BackendContext) (i_3 : Nat) (w_12_0 : mxxMat1) (w_14_0 : mxxMat1) (w_0_0 : mxxMat2) (w_2_0 : Int) (w_13_0 : mxxMat3) (w_15_0 : mxxMat3) (w_16_0 : mxxMat3) (w_17_0 : mxxMat4) (w_18_0 : mxxMat4) (w_20_0 : mxxMat3) (w_21_0 : mxxMat2) (w_26_0 : mxxMat3) (w_27_0 : mxxMat2) (outputs : mxxMat2 × mxxMat2 × Unit) : Prop :=
  0 ≤ (Int.fmod ((Int.ofNat i_3)) (25)) ∧
  (Int.fmod ((Int.ofNat i_3)) (25)) < (1 + (Int.fmod ((Int.ofNat i_3)) (25))) ∧
  (1 + (Int.fmod ((Int.ofNat i_3)) (25))) ≤ 25 ∧
  MxxRuntime.sliceMatrix w_12_0 0 1 (Int.fmod ((Int.ofNat i_3)) (25)) (1 + (Int.fmod ((Int.ofNat i_3)) (25))) w_13_0 ∧
  0 ≤ 0 ∧
  0 < 1 ∧
  1 ≤ 1 ∧
  (25) ≠ 0 ∧
  (25) ≠ 0 ∧
  0 ≤ (Int.fmod ((Int.ofNat i_3)) (25)) ∧
  (Int.fmod ((Int.ofNat i_3)) (25)) < (1 + (Int.fmod ((Int.ofNat i_3)) (25))) ∧
  (1 + (Int.fmod ((Int.ofNat i_3)) (25))) ≤ 25 ∧
  MxxRuntime.sliceMatrix w_14_0 0 1 (Int.fmod ((Int.ofNat i_3)) (25)) (1 + (Int.fmod ((Int.ofNat i_3)) (25))) w_15_0 ∧
  0 ≤ w_2_0 ∧
  w_2_0 < 2 ∧
  2 = 2 ∧
  MxxRuntime.select w_2_0 [w_13_0, w_15_0] w_16_0 ∧
  MxxRuntime.gadgetDecomposeRuns backend 4096 25 w_16_0 w_17_0 ∧
  MxxRuntime.compactCenteredRebaseRuns 2048 w_17_0 w_18_0 ∧
  MxxRuntime.tensorRuns w_0_0 w_20_0 w_21_0 ∧
  MxxRuntime.tensorRuns w_0_0 w_26_0 w_27_0 ∧
  outputs = (w_21_0, (w_27_0, ()))

abbrev scope_811.constraints_0 (backend : MxxRuntime.BackendContext) (i_3 : Nat) (w_3_0 : mxxMat1) (w_5_0 : mxxMat1) (w_2_0 : Int) (w_4_0 : mxxMat3) (w_6_0 : mxxMat3) (w_7_0 : mxxMat3) (w_8_0 : mxxMat4) (w_9_0 : mxxMat4) : Prop :=
  0 ≤ ((Int.ofNat i_3)) ∧
  ((Int.ofNat i_3)) < 50 ∧
  (25) ≠ 0 ∧
  0 ≤ 0 ∧
  0 < 1 ∧
  1 ≤ 1 ∧
  (25) ≠ 0 ∧
  (25) ≠ 0 ∧
  0 ≤ (Int.fmod ((Int.ofNat i_3)) (25)) ∧
  (Int.fmod ((Int.ofNat i_3)) (25)) < (1 + (Int.fmod ((Int.ofNat i_3)) (25))) ∧
  (1 + (Int.fmod ((Int.ofNat i_3)) (25))) ≤ 25 ∧
  MxxRuntime.sliceMatrix w_3_0 0 1 (Int.fmod ((Int.ofNat i_3)) (25)) (1 + (Int.fmod ((Int.ofNat i_3)) (25))) w_4_0 ∧
  0 ≤ 0 ∧
  0 < 1 ∧
  1 ≤ 1 ∧
  (25) ≠ 0 ∧
  (25) ≠ 0 ∧
  0 ≤ (Int.fmod ((Int.ofNat i_3)) (25)) ∧
  (Int.fmod ((Int.ofNat i_3)) (25)) < (1 + (Int.fmod ((Int.ofNat i_3)) (25))) ∧
  (1 + (Int.fmod ((Int.ofNat i_3)) (25))) ≤ 25 ∧
  MxxRuntime.sliceMatrix w_5_0 0 1 (Int.fmod ((Int.ofNat i_3)) (25)) (1 + (Int.fmod ((Int.ofNat i_3)) (25))) w_6_0 ∧
  0 ≤ w_2_0 ∧
  w_2_0 < 2 ∧
  2 = 2 ∧
  MxxRuntime.select w_2_0 [w_4_0, w_6_0] w_7_0 ∧
  MxxRuntime.gadgetDecomposeRuns backend 4096 25 w_7_0 w_8_0 ∧
  MxxRuntime.compactCenteredRebaseRuns 2048 w_8_0 w_9_0 ∧
  0 ≤ 0 ∧
  0 < 1 ∧
  1 ≤ 1 ∧
  (25) ≠ 0 ∧
  (25) ≠ 0

def scope_811 (backend : MxxRuntime.BackendContext) (_ : MxxRuntime.HashModel) (params : Params) (_ : Nat) (_ : Nat) (_ : Nat) (i_3 : Nat) (inputs : mxxMat1 × mxxMat1 × mxxMat1 × mxxMat1 × mxxMat1 × mxxMat1 × mxxMat1 × mxxMat1 × Unit) (outputs : mxxMat2 × mxxMat2 × Unit) : Prop :=
  let _params := params
  let _backend := backend
  let w_1_0 : mxxMat1 := inputs.1
  let w_3_0 : mxxMat1 := inputs.2.1
  let w_5_0 : mxxMat1 := inputs.2.2.1
  let w_11_0 : mxxMat1 := inputs.2.2.2.1
  let w_12_0 : mxxMat1 := inputs.2.2.2.2.1
  let w_14_0 : mxxMat1 := inputs.2.2.2.2.2.1
  let w_22_0 : mxxMat1 := inputs.2.2.2.2.2.2.1
  let w_24_0 : mxxMat1 := inputs.2.2.2.2.2.2.2.1
  let w_0_0 : mxxMat2 := (MxxRuntime.unitRow ((Int.ofNat i_3)) : mxxMat2)
  let w_2_0 : Int := (Int.fdiv ((Int.ofNat i_3)) (25))
  ∃ (w_4_0 : mxxMat3),
    ∃ (w_6_0 : mxxMat3),
      ∃ (w_7_0 : mxxMat3),
        ∃ (w_8_0 : mxxMat4),
          ∃ (w_9_0 : mxxMat4),
            let w_10_0 : mxxMat3 := MxxRuntime.matrixMul w_1_0 w_9_0
            ∃ (w_13_0 : mxxMat3),
              ∃ (w_15_0 : mxxMat3),
                ∃ (w_16_0 : mxxMat3),
                  ∃ (w_17_0 : mxxMat4),
                    ∃ (w_18_0 : mxxMat4),
                      let w_19_0 : mxxMat3 := MxxRuntime.matrixMul w_11_0 w_18_0
                      let w_20_0 : mxxMat3 := MxxRuntime.matrixAdd w_10_0 w_19_0
                      ∃ (w_21_0 : mxxMat2),
                        let w_23_0 : mxxMat3 := MxxRuntime.matrixMul w_22_0 w_9_0
                        let w_25_0 : mxxMat3 := MxxRuntime.matrixMul w_24_0 w_18_0
                        let w_26_0 : mxxMat3 := MxxRuntime.matrixAdd w_23_0 w_25_0
                        ∃ (w_27_0 : mxxMat2),
                          scope_811.constraints_0 backend i_3 w_3_0 w_5_0 w_2_0 w_4_0 w_6_0 w_7_0 w_8_0 w_9_0 ∧
    scope_811.constraints_1 backend i_3 w_12_0 w_14_0 w_0_0 w_2_0 w_13_0 w_15_0 w_16_0 w_17_0 w_18_0 w_20_0 w_21_0 w_26_0 w_27_0 outputs

abbrev scope_1532.constraints_0 (w_1_0 : Fin 50 → mxxMat2) (w_8_0 : Fin 50 → mxxMat2) (w_4_0 : Int) (w_5_0 : mxxMat2) (w_6_0 : mxxMat2) (w_9_0 : mxxMat2) (w_10_0 : mxxMat2) (outputs : mxxMat2 × mxxMat2 × Unit) : Prop :=
  0 ≤ w_4_0 ∧
  w_4_0 < 50 ∧
  MxxRuntime.familyGetDynamic w_1_0 w_4_0 w_5_0 ∧
  0 ≤ w_4_0 ∧
  w_4_0 < 50 ∧
  MxxRuntime.familyGetDynamic w_8_0 w_4_0 w_9_0 ∧
  outputs = (w_6_0, (w_10_0, ()))

def scope_1532 (backend : MxxRuntime.BackendContext) (_ : MxxRuntime.HashModel) (params : Params) (_ : Nat) (_ : Nat) (_ : Nat) (i_3 : Nat) (inputs : mxxMat2 × mxxMat2 × (Fin 50 → mxxMat2) × (Fin 50 → mxxMat2) × Unit) (outputs : mxxMat2 × mxxMat2 × Unit) : Prop :=
  let _params := params
  let _backend := backend
  let w_0_0 : mxxMat2 := inputs.1
  let w_7_0 : mxxMat2 := inputs.2.1
  let w_1_0 : Fin 50 → mxxMat2 := inputs.2.2.1
  let w_8_0 : Fin 50 → mxxMat2 := inputs.2.2.2.1
  let w_2_0 : Int := (Int.ofNat i_3)
  let w_3_0 : Int := 2
  let w_4_0 : Int := (w_2_0 + w_3_0)
  ∃ (w_5_0 : mxxMat2),
    let w_6_0 : mxxMat2 := MxxRuntime.matrixAdd w_0_0 w_5_0
    ∃ (w_9_0 : mxxMat2),
      let w_10_0 : mxxMat2 := MxxRuntime.matrixAdd w_7_0 w_9_0
      scope_1532.constraints_0 w_1_0 w_8_0 w_4_0 w_5_0 w_6_0 w_9_0 w_10_0 outputs

abbrev scope_812.constraints_1 (backend : MxxRuntime.BackendContext) (hashModel : MxxRuntime.HashModel) (i_0 : Nat) (i_3 : Nat) (w_1_0 : ByteArray) (w_2_0 : Int) (w_14_0 : mxxMat1) (w_16_0 : mxxMat1) (w_0_0 : mxxMat2) (w_4_0 : Int) (w_15_0 : mxxMat3) (w_17_0 : mxxMat3) (w_18_0 : mxxMat3) (w_19_0 : mxxMat4) (w_20_0 : mxxMat4) (w_22_0 : mxxMat3) (w_23_0 : mxxMat2) (w_24_0 : mxxMat1) (w_26_0 : mxxMat1) (w_28_0 : mxxMat3) (w_29_0 : mxxMat2) (outputs : mxxMat2 × mxxMat2 × Unit) : Prop :=
  0 < 1 ∧
  1 ≤ 1 ∧
  (25) ≠ 0 ∧
  (25) ≠ 0 ∧
  0 ≤ (Int.fmod ((Int.ofNat i_3)) (25)) ∧
  (Int.fmod ((Int.ofNat i_3)) (25)) < (1 + (Int.fmod ((Int.ofNat i_3)) (25))) ∧
  (1 + (Int.fmod ((Int.ofNat i_3)) (25))) ≤ 25 ∧
  MxxRuntime.sliceMatrix w_14_0 0 1 (Int.fmod ((Int.ofNat i_3)) (25)) (1 + (Int.fmod ((Int.ofNat i_3)) (25))) w_15_0 ∧
  0 ≤ 0 ∧
  0 < 1 ∧
  1 ≤ 1 ∧
  (25) ≠ 0 ∧
  (25) ≠ 0 ∧
  0 ≤ (Int.fmod ((Int.ofNat i_3)) (25)) ∧
  (Int.fmod ((Int.ofNat i_3)) (25)) < (1 + (Int.fmod ((Int.ofNat i_3)) (25))) ∧
  (1 + (Int.fmod ((Int.ofNat i_3)) (25))) ≤ 25 ∧
  MxxRuntime.sliceMatrix w_16_0 0 1 (Int.fmod ((Int.ofNat i_3)) (25)) (1 + (Int.fmod ((Int.ofNat i_3)) (25))) w_17_0 ∧
  0 ≤ w_4_0 ∧
  w_4_0 < 2 ∧
  2 = 2 ∧
  MxxRuntime.select w_4_0 [w_15_0, w_17_0] w_18_0 ∧
  MxxRuntime.gadgetDecomposeRuns backend 4096 25 w_18_0 w_19_0 ∧
  MxxRuntime.compactCenteredRebaseRuns 2048 w_19_0 w_20_0 ∧
  MxxRuntime.tensorRuns w_0_0 w_22_0 w_23_0 ∧
  (2) ≠ 0 ∧
  MxxRuntime.hashSample (hashModel) ([114, 110, 115, 45, 98, 103, 103, 47, 114, 111, 111, 116, 45, 108, 117, 116, 45, 97]) ([.integer w_2_0, .bytes [100, 111, 109, 97, 105, 110], .u64Le ((Int.fdiv ((Int.ofNat i_0)) (2))), .bytes [99, 111, 109, 112, 111, 110, 101, 110, 116], .u64Le (2)]) (w_1_0) w_24_0 ∧
  (2) ≠ 0 ∧
  MxxRuntime.hashSample (hashModel) ([114, 110, 115, 45, 98, 103, 103, 47, 114, 111, 111, 116, 45, 108, 117, 116, 45, 97]) ([.integer w_2_0, .bytes [100, 111, 109, 97, 105, 110], .u64Le ((Int.fdiv ((Int.ofNat i_0)) (2))), .bytes [99, 111, 109, 112, 111, 110, 101, 110, 116], .u64Le (3)]) (w_1_0) w_26_0 ∧
  MxxRuntime.tensorRuns w_0_0 w_28_0 w_29_0 ∧
  outputs = (w_23_0, (w_29_0, ()))

abbrev scope_812.constraints_0 (backend : MxxRuntime.BackendContext) (hashModel : MxxRuntime.HashModel) (i_0 : Nat) (i_3 : Nat) (w_1_0 : ByteArray) (w_2_0 : Int) (w_5_0 : mxxMat1) (w_7_0 : mxxMat1) (w_3_0 : mxxMat1) (w_4_0 : Int) (w_6_0 : mxxMat3) (w_8_0 : mxxMat3) (w_9_0 : mxxMat3) (w_10_0 : mxxMat4) (w_11_0 : mxxMat4) (w_13_0 : mxxMat1) : Prop :=
  0 ≤ ((Int.ofNat i_3)) ∧
  ((Int.ofNat i_3)) < 50 ∧
  (2) ≠ 0 ∧
  MxxRuntime.hashSample (hashModel) ([114, 110, 115, 45, 98, 103, 103, 47, 114, 111, 111, 116, 45, 108, 117, 116, 45, 97]) ([.integer w_2_0, .bytes [100, 111, 109, 97, 105, 110], .u64Le ((Int.fdiv ((Int.ofNat i_0)) (2))), .bytes [99, 111, 109, 112, 111, 110, 101, 110, 116], .u64Le (0)]) (w_1_0) w_3_0 ∧
  (25) ≠ 0 ∧
  0 ≤ 0 ∧
  0 < 1 ∧
  1 ≤ 1 ∧
  (25) ≠ 0 ∧
  (25) ≠ 0 ∧
  0 ≤ (Int.fmod ((Int.ofNat i_3)) (25)) ∧
  (Int.fmod ((Int.ofNat i_3)) (25)) < (1 + (Int.fmod ((Int.ofNat i_3)) (25))) ∧
  (1 + (Int.fmod ((Int.ofNat i_3)) (25))) ≤ 25 ∧
  MxxRuntime.sliceMatrix w_5_0 0 1 (Int.fmod ((Int.ofNat i_3)) (25)) (1 + (Int.fmod ((Int.ofNat i_3)) (25))) w_6_0 ∧
  0 ≤ 0 ∧
  0 < 1 ∧
  1 ≤ 1 ∧
  (25) ≠ 0 ∧
  (25) ≠ 0 ∧
  0 ≤ (Int.fmod ((Int.ofNat i_3)) (25)) ∧
  (Int.fmod ((Int.ofNat i_3)) (25)) < (1 + (Int.fmod ((Int.ofNat i_3)) (25))) ∧
  (1 + (Int.fmod ((Int.ofNat i_3)) (25))) ≤ 25 ∧
  MxxRuntime.sliceMatrix w_7_0 0 1 (Int.fmod ((Int.ofNat i_3)) (25)) (1 + (Int.fmod ((Int.ofNat i_3)) (25))) w_8_0 ∧
  0 ≤ w_4_0 ∧
  w_4_0 < 2 ∧
  2 = 2 ∧
  MxxRuntime.select w_4_0 [w_6_0, w_8_0] w_9_0 ∧
  MxxRuntime.gadgetDecomposeRuns backend 4096 25 w_9_0 w_10_0 ∧
  MxxRuntime.compactCenteredRebaseRuns 2048 w_10_0 w_11_0 ∧
  (2) ≠ 0 ∧
  MxxRuntime.hashSample (hashModel) ([114, 110, 115, 45, 98, 103, 103, 47, 114, 111, 111, 116, 45, 108, 117, 116, 45, 97]) ([.integer w_2_0, .bytes [100, 111, 109, 97, 105, 110], .u64Le ((Int.fdiv ((Int.ofNat i_0)) (2))), .bytes [99, 111, 109, 112, 111, 110, 101, 110, 116], .u64Le (1)]) (w_1_0) w_13_0 ∧
  0 ≤ 0

def scope_812 (backend : MxxRuntime.BackendContext) (hashModel : MxxRuntime.HashModel) (params : Params) (i_0 : Nat) (_ : Nat) (_ : Nat) (i_3 : Nat) (inputs : ByteArray × Int × mxxMat1 × mxxMat1 × mxxMat1 × mxxMat1 × Unit) (outputs : mxxMat2 × mxxMat2 × Unit) : Prop :=
  let _params := params
  let _backend := backend
  let w_1_0 : ByteArray := inputs.1
  let w_2_0 : Int := inputs.2.1
  let w_5_0 : mxxMat1 := inputs.2.2.1
  let w_7_0 : mxxMat1 := inputs.2.2.2.1
  let w_14_0 : mxxMat1 := inputs.2.2.2.2.1
  let w_16_0 : mxxMat1 := inputs.2.2.2.2.2.1
  let w_0_0 : mxxMat2 := (MxxRuntime.unitRow ((Int.ofNat i_3)) : mxxMat2)
  ∃ (w_3_0 : mxxMat1),
    let w_4_0 : Int := (Int.fdiv ((Int.ofNat i_3)) (25))
    ∃ (w_6_0 : mxxMat3),
      ∃ (w_8_0 : mxxMat3),
        ∃ (w_9_0 : mxxMat3),
          ∃ (w_10_0 : mxxMat4),
            ∃ (w_11_0 : mxxMat4),
              let w_12_0 : mxxMat3 := MxxRuntime.matrixMul w_3_0 w_11_0
              ∃ (w_13_0 : mxxMat1),
                ∃ (w_15_0 : mxxMat3),
                  ∃ (w_17_0 : mxxMat3),
                    ∃ (w_18_0 : mxxMat3),
                      ∃ (w_19_0 : mxxMat4),
                        ∃ (w_20_0 : mxxMat4),
                          let w_21_0 : mxxMat3 := MxxRuntime.matrixMul w_13_0 w_20_0
                          let w_22_0 : mxxMat3 := MxxRuntime.matrixAdd w_12_0 w_21_0
                          ∃ (w_23_0 : mxxMat2),
                            ∃ (w_24_0 : mxxMat1),
                              let w_25_0 : mxxMat3 := MxxRuntime.matrixMul w_24_0 w_11_0
                              ∃ (w_26_0 : mxxMat1),
                                let w_27_0 : mxxMat3 := MxxRuntime.matrixMul w_26_0 w_20_0
                                let w_28_0 : mxxMat3 := MxxRuntime.matrixAdd w_25_0 w_27_0
                                ∃ (w_29_0 : mxxMat2),
                                  scope_812.constraints_0 backend hashModel i_0 i_3 w_1_0 w_2_0 w_5_0 w_7_0 w_3_0 w_4_0 w_6_0 w_8_0 w_9_0 w_10_0 w_11_0 w_13_0 ∧
    scope_812.constraints_1 backend hashModel i_0 i_3 w_1_0 w_2_0 w_14_0 w_16_0 w_0_0 w_4_0 w_15_0 w_17_0 w_18_0 w_19_0 w_20_0 w_22_0 w_23_0 w_24_0 w_26_0 w_28_0 w_29_0 outputs

abbrev scope_1533.constraints_0 (w_1_0 : Fin 50 → mxxMat2) (w_8_0 : Fin 50 → mxxMat2) (w_4_0 : Int) (w_5_0 : mxxMat2) (w_6_0 : mxxMat2) (w_9_0 : mxxMat2) (w_10_0 : mxxMat2) (outputs : mxxMat2 × mxxMat2 × Unit) : Prop :=
  0 ≤ w_4_0 ∧
  w_4_0 < 50 ∧
  MxxRuntime.familyGetDynamic w_1_0 w_4_0 w_5_0 ∧
  0 ≤ w_4_0 ∧
  w_4_0 < 50 ∧
  MxxRuntime.familyGetDynamic w_8_0 w_4_0 w_9_0 ∧
  outputs = (w_6_0, (w_10_0, ()))

def scope_1533 (backend : MxxRuntime.BackendContext) (_ : MxxRuntime.HashModel) (params : Params) (_ : Nat) (_ : Nat) (_ : Nat) (i_3 : Nat) (inputs : mxxMat2 × mxxMat2 × (Fin 50 → mxxMat2) × (Fin 50 → mxxMat2) × Unit) (outputs : mxxMat2 × mxxMat2 × Unit) : Prop :=
  let _params := params
  let _backend := backend
  let w_0_0 : mxxMat2 := inputs.1
  let w_7_0 : mxxMat2 := inputs.2.1
  let w_1_0 : Fin 50 → mxxMat2 := inputs.2.2.1
  let w_8_0 : Fin 50 → mxxMat2 := inputs.2.2.2.1
  let w_2_0 : Int := (Int.ofNat i_3)
  let w_3_0 : Int := 2
  let w_4_0 : Int := (w_2_0 + w_3_0)
  ∃ (w_5_0 : mxxMat2),
    let w_6_0 : mxxMat2 := MxxRuntime.matrixAdd w_0_0 w_5_0
    ∃ (w_9_0 : mxxMat2),
      let w_10_0 : mxxMat2 := MxxRuntime.matrixAdd w_7_0 w_9_0
      scope_1533.constraints_0 w_1_0 w_8_0 w_4_0 w_5_0 w_6_0 w_9_0 w_10_0 outputs

abbrev scope_1307.InputType : Type :=
  mxxMat1 × mxxMat1 × mxxMat1 × mxxMat1 × ByteArray × mxxMat1 × (Fin 8 → mxxMat1) × (Fin 8 → mxxMat1) × mxxMat1 × (Fin 8 → mxxMat1) × (Fin 8 → mxxMat1) × mxxMat1 × mxxMat1 × Unit

set_option genInjectivity false in
set_option genSizeOf false in
structure scope_1307.Witness where
  w_4_0 : mxxMat1
  w_7_0 : mxxMat1
  w_9_0 : mxxMat1
  w_11_0 : mxxMat1
  w_13_0 : mxxMat1
  w_15_0 : mxxMat1
  w_17_0 : mxxMat1
  w_19_0 : mxxMat1
  w_20_0 : Fin 50 → mxxMat2
  w_20_1 : Fin 50 → mxxMat2
  w_21_0 : mxxMat2
  w_22_0 : mxxMat2
  w_24_0 : mxxMat2
  w_25_0 : mxxMat2
  w_27_0 : mxxMat2
  w_27_1 : mxxMat2
  w_28_0 : mxxMat1
  w_29_0 : mxxMat1
  w_30_0 : mxxMat1
  w_31_0 : mxxMat1
  w_32_0 : Fin 50 → mxxMat2
  w_32_1 : Fin 50 → mxxMat2
  w_33_0 : mxxMat2
  w_34_0 : mxxMat2
  w_36_0 : mxxMat2
  w_37_0 : mxxMat2
  w_39_0 : mxxMat2
  w_39_1 : mxxMat2
  w_40_0 : mxxMat1
  w_43_0 : mxxMat1
  w_46_0 : mxxMat1
  w_49_0 : mxxMat1

abbrev scope_1307.constraints_3 (w_39_1 : mxxMat2) (w_41_0 : mxxMat1) (w_44_0 : mxxMat1) (w_47_0 : mxxMat1) (w_49_0 : mxxMat1) (w_50_0 : mxxMat1) (outputs : mxxMat1 × mxxMat1 × mxxMat1 × mxxMat1 × Unit) : Prop :=
  50 ≤ 50 ∧
  MxxRuntime.sliceMatrix w_39_1 0 1 25 50 w_49_0 ∧
  outputs = (w_41_0, (w_44_0, (w_47_0, (w_50_0, ()))))

abbrev scope_1307.constraints_2 (backend : MxxRuntime.BackendContext) (hashModel : MxxRuntime.HashModel) (params : Params) (i_0 : Nat) (i_1 : Nat) (i_2 : Nat) (w_32_0 : Fin 50 → mxxMat2) (w_32_1 : Fin 50 → mxxMat2) (w_33_0 : mxxMat2) (w_34_0 : mxxMat2) (w_35_0 : mxxMat2) (w_36_0 : mxxMat2) (w_37_0 : mxxMat2) (w_38_0 : mxxMat2) (w_39_0 : mxxMat2) (w_39_1 : mxxMat2) (w_40_0 : mxxMat1) (w_43_0 : mxxMat1) (w_46_0 : mxxMat1) : Prop :=
  MxxRuntime.familyGetStatic w_32_0 (0) w_33_0 ∧
  MxxRuntime.familyGetStatic w_32_0 (1) w_34_0 ∧
  MxxRuntime.familyGetStatic w_32_1 (0) w_36_0 ∧
  MxxRuntime.familyGetStatic w_32_1 (1) w_37_0 ∧
  0 ≤ (48) ∧
  MxxIR.IterRuns (fun (i : Nat) (current next : mxxMat2 × mxxMat2 × Unit) => scope_1533 backend hashModel params i_0 i_1 i_2 i (current.1, (current.2.1, (w_32_0, (w_32_1, ())))) next) (Int.toNat (48)) (w_35_0, (w_38_0, ())) (w_39_0, (w_39_1, ())) ∧
  0 ≤ 0 ∧
  0 < 1 ∧
  1 ≤ 1 ∧
  0 ≤ 0 ∧
  0 < 25 ∧
  25 ≤ 50 ∧
  MxxRuntime.sliceMatrix w_39_0 0 1 0 25 w_40_0 ∧
  0 ≤ 0 ∧
  0 < 1 ∧
  1 ≤ 1 ∧
  0 ≤ 25 ∧
  25 < 50 ∧
  50 ≤ 50 ∧
  MxxRuntime.sliceMatrix w_39_0 0 1 25 50 w_43_0 ∧
  0 ≤ 0 ∧
  0 < 1 ∧
  1 ≤ 1 ∧
  0 ≤ 0 ∧
  0 < 25 ∧
  25 ≤ 50 ∧
  MxxRuntime.sliceMatrix w_39_1 0 1 0 25 w_46_0 ∧
  0 ≤ 0 ∧
  0 < 1 ∧
  1 ≤ 1 ∧
  0 ≤ 25 ∧
  25 < 50

abbrev scope_1307.constraints_1 (backend : MxxRuntime.BackendContext) (hashModel : MxxRuntime.HashModel) (params : Params) (i_0 : Nat) (i_1 : Nat) (i_2 : Nat) (w_1_0 : ByteArray) (w_2_0 : Int) (w_20_0 : Fin 50 → mxxMat2) (w_20_1 : Fin 50 → mxxMat2) (w_23_0 : mxxMat2) (w_26_0 : mxxMat2) (w_27_0 : mxxMat2) (w_27_1 : mxxMat2) (w_28_0 : mxxMat1) (w_29_0 : mxxMat1) (w_30_0 : mxxMat1) (w_31_0 : mxxMat1) (w_32_0 : Fin 50 → mxxMat2) (w_32_1 : Fin 50 → mxxMat2) : Prop :=
  0 ≤ (48) ∧
  MxxIR.IterRuns (fun (i : Nat) (current next : mxxMat2 × mxxMat2 × Unit) => scope_1532 backend hashModel params i_0 i_1 i_2 i (current.1, (current.2.1, (w_20_0, (w_20_1, ())))) next) (Int.toNat (48)) (w_23_0, (w_26_0, ())) (w_27_0, (w_27_1, ())) ∧
  0 ≤ 0 ∧
  0 < 1 ∧
  1 ≤ 1 ∧
  0 ≤ 0 ∧
  0 < 25 ∧
  25 ≤ 50 ∧
  MxxRuntime.sliceMatrix w_27_0 0 1 0 25 w_28_0 ∧
  0 ≤ 0 ∧
  0 < 1 ∧
  1 ≤ 1 ∧
  0 ≤ 25 ∧
  25 < 50 ∧
  50 ≤ 50 ∧
  MxxRuntime.sliceMatrix w_27_0 0 1 25 50 w_29_0 ∧
  0 ≤ 0 ∧
  0 < 1 ∧
  1 ≤ 1 ∧
  0 ≤ 0 ∧
  0 < 25 ∧
  25 ≤ 50 ∧
  MxxRuntime.sliceMatrix w_27_1 0 1 0 25 w_30_0 ∧
  0 ≤ 0 ∧
  0 < 1 ∧
  1 ≤ 1 ∧
  0 ≤ 25 ∧
  25 < 50 ∧
  50 ≤ 50 ∧
  MxxRuntime.sliceMatrix w_27_1 0 1 25 50 w_31_0 ∧
  (50) = 50 ∧
  (∀ i : Fin 50, scope_812 backend hashModel params i_0 i_1 i_2 i (w_1_0, (w_2_0, (w_28_0, (w_29_0, (w_30_0, (w_31_0, ())))))) ((w_32_0 i), ((w_32_1 i), ())))

abbrev scope_1307.constraints_0 (backend : MxxRuntime.BackendContext) (hashModel : MxxRuntime.HashModel) (params : Params) (i_0 : Nat) (i_1 : Nat) (i_2 : Nat) (w_3_0 : mxxMat1) (w_5_0 : Fin 8 → mxxMat1) (w_8_0 : Fin 8 → mxxMat1) (w_10_0 : mxxMat1) (w_12_0 : Fin 8 → mxxMat1) (w_14_0 : Fin 8 → mxxMat1) (w_16_0 : mxxMat1) (w_18_0 : mxxMat1) (w_4_0 : mxxMat1) (w_6_0 : Int) (w_7_0 : mxxMat1) (w_9_0 : mxxMat1) (w_11_0 : mxxMat1) (w_13_0 : mxxMat1) (w_15_0 : mxxMat1) (w_17_0 : mxxMat1) (w_19_0 : mxxMat1) (w_20_0 : Fin 50 → mxxMat2) (w_20_1 : Fin 50 → mxxMat2) (w_21_0 : mxxMat2) (w_22_0 : mxxMat2) (w_24_0 : mxxMat2) (w_25_0 : mxxMat2) : Prop :=
  0 ≤ ((Int.ofNat i_2)) ∧
  ((Int.ofNat i_2)) < 8 ∧
  0 ≤ ((Int.ofNat i_2)) ∧
  ((Int.ofNat i_2)) < 8 ∧
  MxxRuntime.ringAutomorphismRuns ((MxxIR.selectInt ((Int.ofNat i_2)) [(1), (3), (5), (7), (9), (11), (13), (15)])) w_3_0 w_4_0 ∧
  0 ≤ w_6_0 ∧
  w_6_0 < 8 ∧
  MxxRuntime.familyGetDynamic w_5_0 w_6_0 w_7_0 ∧
  0 ≤ w_6_0 ∧
  w_6_0 < 8 ∧
  MxxRuntime.familyGetDynamic w_8_0 w_6_0 w_9_0 ∧
  0 ≤ ((Int.ofNat i_2)) ∧
  ((Int.ofNat i_2)) < 8 ∧
  MxxRuntime.ringAutomorphismRuns ((MxxIR.selectInt ((Int.ofNat i_2)) [(1), (3), (5), (7), (9), (11), (13), (15)])) w_10_0 w_11_0 ∧
  0 ≤ w_6_0 ∧
  w_6_0 < 8 ∧
  MxxRuntime.familyGetDynamic w_12_0 w_6_0 w_13_0 ∧
  0 ≤ w_6_0 ∧
  w_6_0 < 8 ∧
  MxxRuntime.familyGetDynamic w_14_0 w_6_0 w_15_0 ∧
  0 ≤ ((Int.ofNat i_2)) ∧
  ((Int.ofNat i_2)) < 8 ∧
  MxxRuntime.ringAutomorphismRuns ((MxxIR.selectInt ((Int.ofNat i_2)) [(1), (3), (5), (7), (9), (11), (13), (15)])) w_16_0 w_17_0 ∧
  0 ≤ ((Int.ofNat i_2)) ∧
  ((Int.ofNat i_2)) < 8 ∧
  MxxRuntime.ringAutomorphismRuns ((MxxIR.selectInt ((Int.ofNat i_2)) [(1), (3), (5), (7), (9), (11), (13), (15)])) w_18_0 w_19_0 ∧
  (50) = 50 ∧
  (∀ i : Fin 50, scope_811 backend hashModel params i_0 i_1 i_2 i (w_4_0, (w_7_0, (w_9_0, (w_11_0, (w_13_0, (w_15_0, (w_17_0, (w_19_0, ())))))))) ((w_20_0 i), ((w_20_1 i), ()))) ∧
  MxxRuntime.familyGetStatic w_20_0 (0) w_21_0 ∧
  MxxRuntime.familyGetStatic w_20_0 (1) w_22_0 ∧
  MxxRuntime.familyGetStatic w_20_1 (0) w_24_0 ∧
  MxxRuntime.familyGetStatic w_20_1 (1) w_25_0

abbrev scope_1307.body (backend : MxxRuntime.BackendContext) (hashModel : MxxRuntime.HashModel) (params : Params) (i_0 : Nat) (i_1 : Nat) (i_2 : Nat) (inputs : (scope_1307.InputType)) (outputs : mxxMat1 × mxxMat1 × mxxMat1 × mxxMat1 × Unit) (witness : scope_1307.Witness) : Prop :=
  let _params := params
  let _backend := backend
  let w_0_0 : mxxMat1 := inputs.1
  let w_42_0 : mxxMat1 := inputs.2.1
  let w_45_0 : mxxMat1 := inputs.2.2.1
  let w_48_0 : mxxMat1 := inputs.2.2.2.1
  let w_1_0 : ByteArray := inputs.2.2.2.2.1
  let w_3_0 : mxxMat1 := inputs.2.2.2.2.2.1
  let w_5_0 : Fin 8 → mxxMat1 := inputs.2.2.2.2.2.2.1
  let w_8_0 : Fin 8 → mxxMat1 := inputs.2.2.2.2.2.2.2.1
  let w_10_0 : mxxMat1 := inputs.2.2.2.2.2.2.2.2.1
  let w_12_0 : Fin 8 → mxxMat1 := inputs.2.2.2.2.2.2.2.2.2.1
  let w_14_0 : Fin 8 → mxxMat1 := inputs.2.2.2.2.2.2.2.2.2.2.1
  let w_16_0 : mxxMat1 := inputs.2.2.2.2.2.2.2.2.2.2.2.1
  let w_18_0 : mxxMat1 := inputs.2.2.2.2.2.2.2.2.2.2.2.2.1
  let w_2_0 : Int := (MxxIR.selectInt ((Int.ofNat i_2)) [(1), (3), (5), (7), (9), (11), (13), (15)])
  let w_4_0 := witness.w_4_0
  let w_6_0 : Int := (Int.ofNat i_2)
  let w_7_0 := witness.w_7_0
  let w_9_0 := witness.w_9_0
  let w_11_0 := witness.w_11_0
  let w_13_0 := witness.w_13_0
  let w_15_0 := witness.w_15_0
  let w_17_0 := witness.w_17_0
  let w_19_0 := witness.w_19_0
  let w_20_0 := witness.w_20_0
  let w_20_1 := witness.w_20_1
  let w_21_0 := witness.w_21_0
  let w_22_0 := witness.w_22_0
  let w_23_0 : mxxMat2 := MxxRuntime.matrixAdd w_21_0 w_22_0
  let w_24_0 := witness.w_24_0
  let w_25_0 := witness.w_25_0
  let w_26_0 : mxxMat2 := MxxRuntime.matrixAdd w_24_0 w_25_0
  let w_27_0 := witness.w_27_0
  let w_27_1 := witness.w_27_1
  let w_28_0 := witness.w_28_0
  let w_29_0 := witness.w_29_0
  let w_30_0 := witness.w_30_0
  let w_31_0 := witness.w_31_0
  let w_32_0 := witness.w_32_0
  let w_32_1 := witness.w_32_1
  let w_33_0 := witness.w_33_0
  let w_34_0 := witness.w_34_0
  let w_35_0 : mxxMat2 := MxxRuntime.matrixAdd w_33_0 w_34_0
  let w_36_0 := witness.w_36_0
  let w_37_0 := witness.w_37_0
  let w_38_0 : mxxMat2 := MxxRuntime.matrixAdd w_36_0 w_37_0
  let w_39_0 := witness.w_39_0
  let w_39_1 := witness.w_39_1
  let w_40_0 := witness.w_40_0
  let w_41_0 : mxxMat1 := MxxRuntime.matrixAdd w_0_0 w_40_0
  let w_43_0 := witness.w_43_0
  let w_44_0 : mxxMat1 := MxxRuntime.matrixAdd w_42_0 w_43_0
  let w_46_0 := witness.w_46_0
  let w_47_0 : mxxMat1 := MxxRuntime.matrixAdd w_45_0 w_46_0
  let w_49_0 := witness.w_49_0
  let w_50_0 : mxxMat1 := MxxRuntime.matrixAdd w_48_0 w_49_0
  scope_1307.constraints_0 backend hashModel params i_0 i_1 i_2 w_3_0 w_5_0 w_8_0 w_10_0 w_12_0 w_14_0 w_16_0 w_18_0 w_4_0 w_6_0 w_7_0 w_9_0 w_11_0 w_13_0 w_15_0 w_17_0 w_19_0 w_20_0 w_20_1 w_21_0 w_22_0 w_24_0 w_25_0 ∧
    scope_1307.constraints_1 backend hashModel params i_0 i_1 i_2 w_1_0 w_2_0 w_20_0 w_20_1 w_23_0 w_26_0 w_27_0 w_27_1 w_28_0 w_29_0 w_30_0 w_31_0 w_32_0 w_32_1 ∧
    scope_1307.constraints_2 backend hashModel params i_0 i_1 i_2 w_32_0 w_32_1 w_33_0 w_34_0 w_35_0 w_36_0 w_37_0 w_38_0 w_39_0 w_39_1 w_40_0 w_43_0 w_46_0 ∧
    scope_1307.constraints_3 w_39_1 w_41_0 w_44_0 w_47_0 w_49_0 w_50_0 outputs

def scope_1307 (backend : MxxRuntime.BackendContext) (hashModel : MxxRuntime.HashModel) (params : Params) (i_0 : Nat) (i_1 : Nat) (i_2 : Nat) (inputs : (scope_1307.InputType)) (outputs : mxxMat1 × mxxMat1 × mxxMat1 × mxxMat1 × Unit) : Prop :=
  ∃ witness : scope_1307.Witness,
    scope_1307.body backend hashModel params i_0 i_1 i_2 inputs outputs witness

abbrev scope_813.constraints_2 (hashModel : MxxRuntime.HashModel) (i_0 : Nat) (w_1_0 : ByteArray) (w_2_0 : Int) (w_0_0 : mxxMat2) (w_23_0 : mxxMat2) (w_24_0 : mxxMat1) (w_26_0 : mxxMat1) (w_28_0 : mxxMat3) (w_29_0 : mxxMat2) (outputs : mxxMat2 × mxxMat2 × Unit) : Prop :=
  (2) ≠ 0 ∧
  MxxRuntime.hashSample (hashModel) ([114, 110, 115, 45, 98, 103, 103, 47, 114, 111, 111, 116, 45, 105, 110, 112, 117, 116, 47, 100, 105, 111, 50, 47, 108, 97, 98, 101, 108, 45, 48]) ([.bytes [109, 101, 109, 98, 101, 114], .integer w_2_0, .bytes [100, 111, 109, 97, 105, 110], .u64Le ((Int.fdiv ((Int.ofNat i_0)) (2))), .bytes [99, 111, 109, 112, 111, 110, 101, 110, 116], .u64Le (2)]) (w_1_0) w_24_0 ∧
  (2) ≠ 0 ∧
  MxxRuntime.hashSample (hashModel) ([114, 110, 115, 45, 98, 103, 103, 47, 114, 111, 111, 116, 45, 105, 110, 112, 117, 116, 47, 100, 105, 111, 50, 47, 108, 97, 98, 101, 108, 45, 48]) ([.bytes [109, 101, 109, 98, 101, 114], .integer w_2_0, .bytes [100, 111, 109, 97, 105, 110], .u64Le ((Int.fdiv ((Int.ofNat i_0)) (2))), .bytes [99, 111, 109, 112, 111, 110, 101, 110, 116], .u64Le (3)]) (w_1_0) w_26_0 ∧
  MxxRuntime.tensorRuns w_0_0 w_28_0 w_29_0 ∧
  outputs = (w_23_0, (w_29_0, ()))

abbrev scope_813.constraints_1 (backend : MxxRuntime.BackendContext) (hashModel : MxxRuntime.HashModel) (i_0 : Nat) (i_3 : Nat) (w_1_0 : ByteArray) (w_2_0 : Int) (w_0_0 : mxxMat2) (w_4_0 : Int) (w_10_0 : mxxMat4) (w_11_0 : mxxMat4) (w_13_0 : mxxMat1) (w_14_0 : mxxMat1) (w_15_0 : mxxMat3) (w_16_0 : mxxMat1) (w_17_0 : mxxMat3) (w_18_0 : mxxMat3) (w_19_0 : mxxMat4) (w_20_0 : mxxMat4) (w_22_0 : mxxMat3) (w_23_0 : mxxMat2) : Prop :=
  MxxRuntime.compactCenteredRebaseRuns 2048 w_10_0 w_11_0 ∧
  (2) ≠ 0 ∧
  MxxRuntime.hashSample (hashModel) ([114, 110, 115, 45, 98, 103, 103, 47, 114, 111, 111, 116, 45, 105, 110, 112, 117, 116, 47, 100, 105, 111, 50, 47, 108, 97, 98, 101, 108, 45, 48]) ([.bytes [109, 101, 109, 98, 101, 114], .integer w_2_0, .bytes [100, 111, 109, 97, 105, 110], .u64Le ((Int.fdiv ((Int.ofNat i_0)) (2))), .bytes [99, 111, 109, 112, 111, 110, 101, 110, 116], .u64Le (1)]) (w_1_0) w_13_0 ∧
  (2) ≠ 0 ∧
  MxxRuntime.hashSample (hashModel) ([114, 110, 115, 45, 98, 103, 103, 47, 114, 111, 111, 116, 45, 105, 110, 112, 117, 116, 47, 100, 105, 111, 50, 47, 111, 110, 101, 45, 112, 114, 105, 118, 97, 116, 101]) ([.bytes [100, 111, 109, 97, 105, 110], .u64Le ((Int.fdiv ((Int.ofNat i_0)) (2))), .bytes [99, 111, 109, 112, 111, 110, 101, 110, 116], .u64Le (2)]) (w_1_0) w_14_0 ∧
  0 ≤ 0 ∧
  0 < 1 ∧
  1 ≤ 1 ∧
  (25) ≠ 0 ∧
  (25) ≠ 0 ∧
  0 ≤ (Int.fmod ((Int.ofNat i_3)) (25)) ∧
  (Int.fmod ((Int.ofNat i_3)) (25)) < (1 + (Int.fmod ((Int.ofNat i_3)) (25))) ∧
  (1 + (Int.fmod ((Int.ofNat i_3)) (25))) ≤ 25 ∧
  MxxRuntime.sliceMatrix w_14_0 0 1 (Int.fmod ((Int.ofNat i_3)) (25)) (1 + (Int.fmod ((Int.ofNat i_3)) (25))) w_15_0 ∧
  (2) ≠ 0 ∧
  MxxRuntime.hashSample (hashModel) ([114, 110, 115, 45, 98, 103, 103, 47, 114, 111, 111, 116, 45, 105, 110, 112, 117, 116, 47, 100, 105, 111, 50, 47, 111, 110, 101, 45, 112, 114, 105, 118, 97, 116, 101]) ([.bytes [100, 111, 109, 97, 105, 110], .u64Le ((Int.fdiv ((Int.ofNat i_0)) (2))), .bytes [99, 111, 109, 112, 111, 110, 101, 110, 116], .u64Le (3)]) (w_1_0) w_16_0 ∧
  0 ≤ 0 ∧
  0 < 1 ∧
  1 ≤ 1 ∧
  (25) ≠ 0 ∧
  (25) ≠ 0 ∧
  0 ≤ (Int.fmod ((Int.ofNat i_3)) (25)) ∧
  (Int.fmod ((Int.ofNat i_3)) (25)) < (1 + (Int.fmod ((Int.ofNat i_3)) (25))) ∧
  (1 + (Int.fmod ((Int.ofNat i_3)) (25))) ≤ 25 ∧
  MxxRuntime.sliceMatrix w_16_0 0 1 (Int.fmod ((Int.ofNat i_3)) (25)) (1 + (Int.fmod ((Int.ofNat i_3)) (25))) w_17_0 ∧
  0 ≤ w_4_0 ∧
  w_4_0 < 2 ∧
  2 = 2 ∧
  MxxRuntime.select w_4_0 [w_15_0, w_17_0] w_18_0 ∧
  MxxRuntime.gadgetDecomposeRuns backend 4096 25 w_18_0 w_19_0 ∧
  MxxRuntime.compactCenteredRebaseRuns 2048 w_19_0 w_20_0 ∧
  MxxRuntime.tensorRuns w_0_0 w_22_0 w_23_0

abbrev scope_813.constraints_0 (backend : MxxRuntime.BackendContext) (hashModel : MxxRuntime.HashModel) (i_0 : Nat) (i_3 : Nat) (w_1_0 : ByteArray) (w_2_0 : Int) (w_3_0 : mxxMat1) (w_4_0 : Int) (w_5_0 : mxxMat1) (w_6_0 : mxxMat3) (w_7_0 : mxxMat1) (w_8_0 : mxxMat3) (w_9_0 : mxxMat3) (w_10_0 : mxxMat4) : Prop :=
  0 ≤ ((Int.ofNat i_3)) ∧
  ((Int.ofNat i_3)) < 50 ∧
  (2) ≠ 0 ∧
  MxxRuntime.hashSample (hashModel) ([114, 110, 115, 45, 98, 103, 103, 47, 114, 111, 111, 116, 45, 105, 110, 112, 117, 116, 47, 100, 105, 111, 50, 47, 108, 97, 98, 101, 108, 45, 48]) ([.bytes [109, 101, 109, 98, 101, 114], .integer w_2_0, .bytes [100, 111, 109, 97, 105, 110], .u64Le ((Int.fdiv ((Int.ofNat i_0)) (2))), .bytes [99, 111, 109, 112, 111, 110, 101, 110, 116], .u64Le (0)]) (w_1_0) w_3_0 ∧
  (25) ≠ 0 ∧
  (2) ≠ 0 ∧
  MxxRuntime.hashSample (hashModel) ([114, 110, 115, 45, 98, 103, 103, 47, 114, 111, 111, 116, 45, 105, 110, 112, 117, 116, 47, 100, 105, 111, 50, 47, 111, 110, 101, 45, 112, 114, 105, 118, 97, 116, 101]) ([.bytes [100, 111, 109, 97, 105, 110], .u64Le ((Int.fdiv ((Int.ofNat i_0)) (2))), .bytes [99, 111, 109, 112, 111, 110, 101, 110, 116], .u64Le (0)]) (w_1_0) w_5_0 ∧
  0 ≤ 0 ∧
  0 < 1 ∧
  1 ≤ 1 ∧
  (25) ≠ 0 ∧
  (25) ≠ 0 ∧
  0 ≤ (Int.fmod ((Int.ofNat i_3)) (25)) ∧
  (Int.fmod ((Int.ofNat i_3)) (25)) < (1 + (Int.fmod ((Int.ofNat i_3)) (25))) ∧
  (1 + (Int.fmod ((Int.ofNat i_3)) (25))) ≤ 25 ∧
  MxxRuntime.sliceMatrix w_5_0 0 1 (Int.fmod ((Int.ofNat i_3)) (25)) (1 + (Int.fmod ((Int.ofNat i_3)) (25))) w_6_0 ∧
  (2) ≠ 0 ∧
  MxxRuntime.hashSample (hashModel) ([114, 110, 115, 45, 98, 103, 103, 47, 114, 111, 111, 116, 45, 105, 110, 112, 117, 116, 47, 100, 105, 111, 50, 47, 111, 110, 101, 45, 112, 114, 105, 118, 97, 116, 101]) ([.bytes [100, 111, 109, 97, 105, 110], .u64Le ((Int.fdiv ((Int.ofNat i_0)) (2))), .bytes [99, 111, 109, 112, 111, 110, 101, 110, 116], .u64Le (1)]) (w_1_0) w_7_0 ∧
  0 ≤ 0 ∧
  0 < 1 ∧
  1 ≤ 1 ∧
  (25) ≠ 0 ∧
  (25) ≠ 0 ∧
  0 ≤ (Int.fmod ((Int.ofNat i_3)) (25)) ∧
  (Int.fmod ((Int.ofNat i_3)) (25)) < (1 + (Int.fmod ((Int.ofNat i_3)) (25))) ∧
  (1 + (Int.fmod ((Int.ofNat i_3)) (25))) ≤ 25 ∧
  MxxRuntime.sliceMatrix w_7_0 0 1 (Int.fmod ((Int.ofNat i_3)) (25)) (1 + (Int.fmod ((Int.ofNat i_3)) (25))) w_8_0 ∧
  0 ≤ w_4_0 ∧
  w_4_0 < 2 ∧
  2 = 2 ∧
  MxxRuntime.select w_4_0 [w_6_0, w_8_0] w_9_0 ∧
  MxxRuntime.gadgetDecomposeRuns backend 4096 25 w_9_0 w_10_0

def scope_813 (backend : MxxRuntime.BackendContext) (hashModel : MxxRuntime.HashModel) (params : Params) (i_0 : Nat) (_ : Nat) (_ : Nat) (i_3 : Nat) (inputs : ByteArray × Int × Unit) (outputs : mxxMat2 × mxxMat2 × Unit) : Prop :=
  let _params := params
  let _backend := backend
  let w_1_0 : ByteArray := inputs.1
  let w_2_0 : Int := inputs.2.1
  let w_0_0 : mxxMat2 := (MxxRuntime.unitRow ((Int.ofNat i_3)) : mxxMat2)
  ∃ (w_3_0 : mxxMat1),
    let w_4_0 : Int := (Int.fdiv ((Int.ofNat i_3)) (25))
    ∃ (w_5_0 : mxxMat1),
      ∃ (w_6_0 : mxxMat3),
        ∃ (w_7_0 : mxxMat1),
          ∃ (w_8_0 : mxxMat3),
            ∃ (w_9_0 : mxxMat3),
              ∃ (w_10_0 : mxxMat4),
                ∃ (w_11_0 : mxxMat4),
                  let w_12_0 : mxxMat3 := MxxRuntime.matrixMul w_3_0 w_11_0
                  ∃ (w_13_0 : mxxMat1),
                    ∃ (w_14_0 : mxxMat1),
                      ∃ (w_15_0 : mxxMat3),
                        ∃ (w_16_0 : mxxMat1),
                          ∃ (w_17_0 : mxxMat3),
                            ∃ (w_18_0 : mxxMat3),
                              ∃ (w_19_0 : mxxMat4),
                                ∃ (w_20_0 : mxxMat4),
                                  let w_21_0 : mxxMat3 := MxxRuntime.matrixMul w_13_0 w_20_0
                                  let w_22_0 : mxxMat3 := MxxRuntime.matrixAdd w_12_0 w_21_0
                                  ∃ (w_23_0 : mxxMat2),
                                    ∃ (w_24_0 : mxxMat1),
                                      let w_25_0 : mxxMat3 := MxxRuntime.matrixMul w_24_0 w_11_0
                                      ∃ (w_26_0 : mxxMat1),
                                        let w_27_0 : mxxMat3 := MxxRuntime.matrixMul w_26_0 w_20_0
                                        let w_28_0 : mxxMat3 := MxxRuntime.matrixAdd w_25_0 w_27_0
                                        ∃ (w_29_0 : mxxMat2),
                                          scope_813.constraints_0 backend hashModel i_0 i_3 w_1_0 w_2_0 w_3_0 w_4_0 w_5_0 w_6_0 w_7_0 w_8_0 w_9_0 w_10_0 ∧
    scope_813.constraints_1 backend hashModel i_0 i_3 w_1_0 w_2_0 w_0_0 w_4_0 w_10_0 w_11_0 w_13_0 w_14_0 w_15_0 w_16_0 w_17_0 w_18_0 w_19_0 w_20_0 w_22_0 w_23_0 ∧
    scope_813.constraints_2 hashModel i_0 w_1_0 w_2_0 w_0_0 w_23_0 w_24_0 w_26_0 w_28_0 w_29_0 outputs

abbrev scope_1534.constraints_0 (w_1_0 : Fin 50 → mxxMat2) (w_8_0 : Fin 50 → mxxMat2) (w_4_0 : Int) (w_5_0 : mxxMat2) (w_6_0 : mxxMat2) (w_9_0 : mxxMat2) (w_10_0 : mxxMat2) (outputs : mxxMat2 × mxxMat2 × Unit) : Prop :=
  0 ≤ w_4_0 ∧
  w_4_0 < 50 ∧
  MxxRuntime.familyGetDynamic w_1_0 w_4_0 w_5_0 ∧
  0 ≤ w_4_0 ∧
  w_4_0 < 50 ∧
  MxxRuntime.familyGetDynamic w_8_0 w_4_0 w_9_0 ∧
  outputs = (w_6_0, (w_10_0, ()))

def scope_1534 (backend : MxxRuntime.BackendContext) (_ : MxxRuntime.HashModel) (params : Params) (_ : Nat) (_ : Nat) (_ : Nat) (i_3 : Nat) (inputs : mxxMat2 × mxxMat2 × (Fin 50 → mxxMat2) × (Fin 50 → mxxMat2) × Unit) (outputs : mxxMat2 × mxxMat2 × Unit) : Prop :=
  let _params := params
  let _backend := backend
  let w_0_0 : mxxMat2 := inputs.1
  let w_7_0 : mxxMat2 := inputs.2.1
  let w_1_0 : Fin 50 → mxxMat2 := inputs.2.2.1
  let w_8_0 : Fin 50 → mxxMat2 := inputs.2.2.2.1
  let w_2_0 : Int := (Int.ofNat i_3)
  let w_3_0 : Int := 2
  let w_4_0 : Int := (w_2_0 + w_3_0)
  ∃ (w_5_0 : mxxMat2),
    let w_6_0 : mxxMat2 := MxxRuntime.matrixAdd w_0_0 w_5_0
    ∃ (w_9_0 : mxxMat2),
      let w_10_0 : mxxMat2 := MxxRuntime.matrixAdd w_7_0 w_9_0
      scope_1534.constraints_0 w_1_0 w_8_0 w_4_0 w_5_0 w_6_0 w_9_0 w_10_0 outputs

abbrev scope_814.constraints_2 (backend : MxxRuntime.BackendContext) (i_3 : Nat) (w_13_0 : mxxMat1) (w_15_0 : mxxMat1) (w_0_0 : mxxMat2) (w_2_0 : Int) (w_9_0 : mxxMat4) (w_10_0 : mxxMat4) (w_14_0 : mxxMat3) (w_16_0 : mxxMat3) (w_17_0 : mxxMat3) (w_18_0 : mxxMat4) (w_19_0 : mxxMat4) (w_21_0 : mxxMat3) (w_22_0 : mxxMat2) (w_27_0 : mxxMat3) (w_28_0 : mxxMat2) (outputs : mxxMat2 × mxxMat2 × Unit) : Prop :=
  MxxRuntime.compactCenteredRebaseRuns 2048 w_9_0 w_10_0 ∧
  0 ≤ 0 ∧
  0 < 1 ∧
  1 ≤ 1 ∧
  (25) ≠ 0 ∧
  (25) ≠ 0 ∧
  0 ≤ (Int.fmod ((Int.ofNat i_3)) (25)) ∧
  (Int.fmod ((Int.ofNat i_3)) (25)) < (1 + (Int.fmod ((Int.ofNat i_3)) (25))) ∧
  (1 + (Int.fmod ((Int.ofNat i_3)) (25))) ≤ 25 ∧
  MxxRuntime.sliceMatrix w_13_0 0 1 (Int.fmod ((Int.ofNat i_3)) (25)) (1 + (Int.fmod ((Int.ofNat i_3)) (25))) w_14_0 ∧
  0 ≤ 0 ∧
  0 < 1 ∧
  1 ≤ 1 ∧
  (25) ≠ 0 ∧
  (25) ≠ 0 ∧
  0 ≤ (Int.fmod ((Int.ofNat i_3)) (25)) ∧
  (Int.fmod ((Int.ofNat i_3)) (25)) < (1 + (Int.fmod ((Int.ofNat i_3)) (25))) ∧
  (1 + (Int.fmod ((Int.ofNat i_3)) (25))) ≤ 25 ∧
  MxxRuntime.sliceMatrix w_15_0 0 1 (Int.fmod ((Int.ofNat i_3)) (25)) (1 + (Int.fmod ((Int.ofNat i_3)) (25))) w_16_0 ∧
  0 ≤ w_2_0 ∧
  w_2_0 < 2 ∧
  2 = 2 ∧
  MxxRuntime.select w_2_0 [w_14_0, w_16_0] w_17_0 ∧
  MxxRuntime.gadgetDecomposeRuns backend 4096 25 w_17_0 w_18_0 ∧
  MxxRuntime.compactCenteredRebaseRuns 2048 w_18_0 w_19_0 ∧
  MxxRuntime.tensorRuns w_0_0 w_21_0 w_22_0 ∧
  MxxRuntime.tensorRuns w_0_0 w_27_0 w_28_0 ∧
  outputs = (w_22_0, (w_28_0, ()))

abbrev scope_814.constraints_1 (backend : MxxRuntime.BackendContext) (hashModel : MxxRuntime.HashModel) (i_0 : Nat) (i_1 : Nat) (i_2 : Nat) (i_3 : Nat) (w_3_0 : ByteArray) (w_2_0 : Int) (w_5_0 : mxxMat3) (w_6_0 : mxxMat1) (w_7_0 : mxxMat3) (w_8_0 : mxxMat3) (w_9_0 : mxxMat4) : Prop :=
  (1100) ≠ 0 ∧
  (5) ≠ 0 ∧
  (25) ≠ 0 ∧
  (1100) ≠ 0 ∧
  (5) ≠ 0 ∧
  (25) ≠ 0 ∧
  (8800) ≠ 0 ∧
  (1100) ≠ 0 ∧
  (1100) ≠ 0 ∧
  (5) ≠ 0 ∧
  (25) ≠ 0 ∧
  (1100) ≠ 0 ∧
  (5) ≠ 0 ∧
  (25) ≠ 0 ∧
  (8800) ≠ 0 ∧
  (2) ≠ 0 ∧
  (2) ≠ 0 ∧
  MxxRuntime.hashSample (hashModel) ([114, 110, 115, 45, 98, 103, 103, 47, 114, 104, 115, 47, 82, 104, 115, 73, 100, 40, 51, 41, 47, 48, 47, 49]) ([.bytes [112, 97, 114, 97, 109, 101, 116, 101, 114, 115], .decimal (mxxNat4), .bytes [112, 114, 111, 103, 114, 97, 109], .decimal (mxxNat6), .bytes [109, 101, 109, 98, 101, 114], .integer (((2 * (Int.fdiv (((((1 + (Int.ofNat i_2)) + (1000 * (Int.fdiv (8800) (1100)))) + ((25 * (Int.fdiv (8800) (1100))) * (Int.fdiv ((Int.fdiv ((Int.ofNat i_1)) (5))) (25)))) + ((Int.fdiv (8800) (1100)) * (Int.fmod ((Int.fdiv ((Int.ofNat i_1)) (5))) (25))))) (8800))) + (2 * (Int.fmod (((((1 + (Int.ofNat i_2)) + (1000 * (Int.fdiv (8800) (1100)))) + ((25 * (Int.fdiv (8800) (1100))) * (Int.fdiv ((Int.fdiv ((Int.ofNat i_1)) (5))) (25)))) + ((Int.fdiv (8800) (1100)) * (Int.fmod ((Int.fdiv ((Int.ofNat i_1)) (5))) (25))))) (8800))))), .bytes [100, 111, 109, 97, 105, 110], .u64Le ((Int.fdiv ((Int.ofNat i_0)) (2))), .u64Le ((Int.fmod ((Int.ofNat i_0)) (2))), .bytes [99, 111, 109, 112, 111, 110, 101, 110, 116], .u64Le (1)]) (w_3_0) w_6_0 ∧
  0 ≤ 0 ∧
  0 < 1 ∧
  1 ≤ 1 ∧
  (25) ≠ 0 ∧
  (25) ≠ 0 ∧
  0 ≤ (Int.fmod ((Int.ofNat i_3)) (25)) ∧
  (Int.fmod ((Int.ofNat i_3)) (25)) < (1 + (Int.fmod ((Int.ofNat i_3)) (25))) ∧
  (1 + (Int.fmod ((Int.ofNat i_3)) (25))) ≤ 25 ∧
  MxxRuntime.sliceMatrix w_6_0 0 1 (Int.fmod ((Int.ofNat i_3)) (25)) (1 + (Int.fmod ((Int.ofNat i_3)) (25))) w_7_0 ∧
  0 ≤ w_2_0 ∧
  w_2_0 < 2 ∧
  2 = 2 ∧
  MxxRuntime.select w_2_0 [w_5_0, w_7_0] w_8_0 ∧
  MxxRuntime.gadgetDecomposeRuns backend 4096 25 w_8_0 w_9_0

abbrev scope_814.constraints_0 (hashModel : MxxRuntime.HashModel) (i_0 : Nat) (i_1 : Nat) (i_2 : Nat) (i_3 : Nat) (w_3_0 : ByteArray) (w_4_0 : mxxMat1) (w_5_0 : mxxMat3) : Prop :=
  0 ≤ ((Int.ofNat i_3)) ∧
  ((Int.ofNat i_3)) < 50 ∧
  (25) ≠ 0 ∧
  (1100) ≠ 0 ∧
  (1100) ≠ 0 ∧
  (5) ≠ 0 ∧
  (25) ≠ 0 ∧
  (1100) ≠ 0 ∧
  (5) ≠ 0 ∧
  (25) ≠ 0 ∧
  (8800) ≠ 0 ∧
  (1100) ≠ 0 ∧
  (1100) ≠ 0 ∧
  (5) ≠ 0 ∧
  (25) ≠ 0 ∧
  (1100) ≠ 0 ∧
  (5) ≠ 0 ∧
  (25) ≠ 0 ∧
  (8800) ≠ 0 ∧
  (2) ≠ 0 ∧
  (2) ≠ 0 ∧
  MxxRuntime.hashSample (hashModel) ([114, 110, 115, 45, 98, 103, 103, 47, 114, 104, 115, 47, 82, 104, 115, 73, 100, 40, 51, 41, 47, 48, 47, 49]) ([.bytes [112, 97, 114, 97, 109, 101, 116, 101, 114, 115], .decimal (mxxNat4), .bytes [112, 114, 111, 103, 114, 97, 109], .decimal (mxxNat6), .bytes [109, 101, 109, 98, 101, 114], .integer (((2 * (Int.fdiv (((((1 + (Int.ofNat i_2)) + (1000 * (Int.fdiv (8800) (1100)))) + ((25 * (Int.fdiv (8800) (1100))) * (Int.fdiv ((Int.fdiv ((Int.ofNat i_1)) (5))) (25)))) + ((Int.fdiv (8800) (1100)) * (Int.fmod ((Int.fdiv ((Int.ofNat i_1)) (5))) (25))))) (8800))) + (2 * (Int.fmod (((((1 + (Int.ofNat i_2)) + (1000 * (Int.fdiv (8800) (1100)))) + ((25 * (Int.fdiv (8800) (1100))) * (Int.fdiv ((Int.fdiv ((Int.ofNat i_1)) (5))) (25)))) + ((Int.fdiv (8800) (1100)) * (Int.fmod ((Int.fdiv ((Int.ofNat i_1)) (5))) (25))))) (8800))))), .bytes [100, 111, 109, 97, 105, 110], .u64Le ((Int.fdiv ((Int.ofNat i_0)) (2))), .u64Le ((Int.fmod ((Int.ofNat i_0)) (2))), .bytes [99, 111, 109, 112, 111, 110, 101, 110, 116], .u64Le (0)]) (w_3_0) w_4_0 ∧
  0 ≤ 0 ∧
  0 < 1 ∧
  1 ≤ 1 ∧
  (25) ≠ 0 ∧
  (25) ≠ 0 ∧
  0 ≤ (Int.fmod ((Int.ofNat i_3)) (25)) ∧
  (Int.fmod ((Int.ofNat i_3)) (25)) < (1 + (Int.fmod ((Int.ofNat i_3)) (25))) ∧
  (1 + (Int.fmod ((Int.ofNat i_3)) (25))) ≤ 25 ∧
  MxxRuntime.sliceMatrix w_4_0 0 1 (Int.fmod ((Int.ofNat i_3)) (25)) (1 + (Int.fmod ((Int.ofNat i_3)) (25))) w_5_0 ∧
  (1100) ≠ 0

def scope_814 (backend : MxxRuntime.BackendContext) (hashModel : MxxRuntime.HashModel) (params : Params) (i_0 : Nat) (i_1 : Nat) (i_2 : Nat) (i_3 : Nat) (inputs : mxxMat1 × ByteArray × mxxMat1 × mxxMat1 × mxxMat1 × mxxMat1 × mxxMat1 × Unit) (outputs : mxxMat2 × mxxMat2 × Unit) : Prop :=
  let _params := params
  let _backend := backend
  let w_1_0 : mxxMat1 := inputs.1
  let w_3_0 : ByteArray := inputs.2.1
  let w_12_0 : mxxMat1 := inputs.2.2.1
  let w_13_0 : mxxMat1 := inputs.2.2.2.1
  let w_15_0 : mxxMat1 := inputs.2.2.2.2.1
  let w_23_0 : mxxMat1 := inputs.2.2.2.2.2.1
  let w_25_0 : mxxMat1 := inputs.2.2.2.2.2.2.1
  let w_0_0 : mxxMat2 := (MxxRuntime.unitRow ((Int.ofNat i_3)) : mxxMat2)
  let w_2_0 : Int := (Int.fdiv ((Int.ofNat i_3)) (25))
  ∃ (w_4_0 : mxxMat1),
    ∃ (w_5_0 : mxxMat3),
      ∃ (w_6_0 : mxxMat1),
        ∃ (w_7_0 : mxxMat3),
          ∃ (w_8_0 : mxxMat3),
            ∃ (w_9_0 : mxxMat4),
              ∃ (w_10_0 : mxxMat4),
                let w_11_0 : mxxMat3 := MxxRuntime.matrixMul w_1_0 w_10_0
                ∃ (w_14_0 : mxxMat3),
                  ∃ (w_16_0 : mxxMat3),
                    ∃ (w_17_0 : mxxMat3),
                      ∃ (w_18_0 : mxxMat4),
                        ∃ (w_19_0 : mxxMat4),
                          let w_20_0 : mxxMat3 := MxxRuntime.matrixMul w_12_0 w_19_0
                          let w_21_0 : mxxMat3 := MxxRuntime.matrixAdd w_11_0 w_20_0
                          ∃ (w_22_0 : mxxMat2),
                            let w_24_0 : mxxMat3 := MxxRuntime.matrixMul w_23_0 w_10_0
                            let w_26_0 : mxxMat3 := MxxRuntime.matrixMul w_25_0 w_19_0
                            let w_27_0 : mxxMat3 := MxxRuntime.matrixAdd w_24_0 w_26_0
                            ∃ (w_28_0 : mxxMat2),
                              scope_814.constraints_0 hashModel i_0 i_1 i_2 i_3 w_3_0 w_4_0 w_5_0 ∧
    scope_814.constraints_1 backend hashModel i_0 i_1 i_2 i_3 w_3_0 w_2_0 w_5_0 w_6_0 w_7_0 w_8_0 w_9_0 ∧
    scope_814.constraints_2 backend i_3 w_13_0 w_15_0 w_0_0 w_2_0 w_9_0 w_10_0 w_14_0 w_16_0 w_17_0 w_18_0 w_19_0 w_21_0 w_22_0 w_27_0 w_28_0 outputs

abbrev scope_1535.constraints_0 (w_1_0 : Fin 50 → mxxMat2) (w_8_0 : Fin 50 → mxxMat2) (w_4_0 : Int) (w_5_0 : mxxMat2) (w_6_0 : mxxMat2) (w_9_0 : mxxMat2) (w_10_0 : mxxMat2) (outputs : mxxMat2 × mxxMat2 × Unit) : Prop :=
  0 ≤ w_4_0 ∧
  w_4_0 < 50 ∧
  MxxRuntime.familyGetDynamic w_1_0 w_4_0 w_5_0 ∧
  0 ≤ w_4_0 ∧
  w_4_0 < 50 ∧
  MxxRuntime.familyGetDynamic w_8_0 w_4_0 w_9_0 ∧
  outputs = (w_6_0, (w_10_0, ()))

def scope_1535 (backend : MxxRuntime.BackendContext) (_ : MxxRuntime.HashModel) (params : Params) (_ : Nat) (_ : Nat) (_ : Nat) (i_3 : Nat) (inputs : mxxMat2 × mxxMat2 × (Fin 50 → mxxMat2) × (Fin 50 → mxxMat2) × Unit) (outputs : mxxMat2 × mxxMat2 × Unit) : Prop :=
  let _params := params
  let _backend := backend
  let w_0_0 : mxxMat2 := inputs.1
  let w_7_0 : mxxMat2 := inputs.2.1
  let w_1_0 : Fin 50 → mxxMat2 := inputs.2.2.1
  let w_8_0 : Fin 50 → mxxMat2 := inputs.2.2.2.1
  let w_2_0 : Int := (Int.ofNat i_3)
  let w_3_0 : Int := 2
  let w_4_0 : Int := (w_2_0 + w_3_0)
  ∃ (w_5_0 : mxxMat2),
    let w_6_0 : mxxMat2 := MxxRuntime.matrixAdd w_0_0 w_5_0
    ∃ (w_9_0 : mxxMat2),
      let w_10_0 : mxxMat2 := MxxRuntime.matrixAdd w_7_0 w_9_0
      scope_1535.constraints_0 w_1_0 w_8_0 w_4_0 w_5_0 w_6_0 w_9_0 w_10_0 outputs

abbrev scope_925.constraints_2 (hashModel : MxxRuntime.HashModel) (i_0 : Nat) (w_1_0 : ByteArray) (w_2_0 : Int) (w_0_0 : mxxMat2) (w_23_0 : mxxMat2) (w_24_0 : mxxMat1) (w_26_0 : mxxMat1) (w_28_0 : mxxMat3) (w_29_0 : mxxMat2) (outputs : mxxMat2 × mxxMat2 × Unit) : Prop :=
  (2) ≠ 0 ∧
  MxxRuntime.hashSample (hashModel) ([114, 110, 115, 45, 98, 103, 103, 47, 114, 111, 111, 116, 45, 105, 110, 112, 117, 116, 47, 100, 105, 111, 50, 47, 108, 97, 98, 101, 108, 45, 48]) ([.bytes [109, 101, 109, 98, 101, 114], .integer w_2_0, .bytes [100, 111, 109, 97, 105, 110], .u64Le ((Int.fdiv ((Int.ofNat i_0)) (2))), .bytes [99, 111, 109, 112, 111, 110, 101, 110, 116], .u64Le (2)]) (w_1_0) w_24_0 ∧
  (2) ≠ 0 ∧
  MxxRuntime.hashSample (hashModel) ([114, 110, 115, 45, 98, 103, 103, 47, 114, 111, 111, 116, 45, 105, 110, 112, 117, 116, 47, 100, 105, 111, 50, 47, 108, 97, 98, 101, 108, 45, 48]) ([.bytes [109, 101, 109, 98, 101, 114], .integer w_2_0, .bytes [100, 111, 109, 97, 105, 110], .u64Le ((Int.fdiv ((Int.ofNat i_0)) (2))), .bytes [99, 111, 109, 112, 111, 110, 101, 110, 116], .u64Le (3)]) (w_1_0) w_26_0 ∧
  MxxRuntime.tensorRuns w_0_0 w_28_0 w_29_0 ∧
  outputs = (w_23_0, (w_29_0, ()))

abbrev scope_925.constraints_1 (backend : MxxRuntime.BackendContext) (hashModel : MxxRuntime.HashModel) (i_0 : Nat) (i_4 : Nat) (w_1_0 : ByteArray) (w_2_0 : Int) (w_0_0 : mxxMat2) (w_4_0 : Int) (w_10_0 : mxxMat4) (w_11_0 : mxxMat4) (w_13_0 : mxxMat1) (w_14_0 : mxxMat1) (w_15_0 : mxxMat3) (w_16_0 : mxxMat1) (w_17_0 : mxxMat3) (w_18_0 : mxxMat3) (w_19_0 : mxxMat4) (w_20_0 : mxxMat4) (w_22_0 : mxxMat3) (w_23_0 : mxxMat2) : Prop :=
  MxxRuntime.compactCenteredRebaseRuns 2048 w_10_0 w_11_0 ∧
  (2) ≠ 0 ∧
  MxxRuntime.hashSample (hashModel) ([114, 110, 115, 45, 98, 103, 103, 47, 114, 111, 111, 116, 45, 105, 110, 112, 117, 116, 47, 100, 105, 111, 50, 47, 108, 97, 98, 101, 108, 45, 48]) ([.bytes [109, 101, 109, 98, 101, 114], .integer w_2_0, .bytes [100, 111, 109, 97, 105, 110], .u64Le ((Int.fdiv ((Int.ofNat i_0)) (2))), .bytes [99, 111, 109, 112, 111, 110, 101, 110, 116], .u64Le (1)]) (w_1_0) w_13_0 ∧
  (2) ≠ 0 ∧
  MxxRuntime.hashSample (hashModel) ([114, 110, 115, 45, 98, 103, 103, 47, 114, 111, 111, 116, 45, 105, 110, 112, 117, 116, 47, 100, 105, 111, 50, 47, 111, 110, 101, 45, 112, 114, 105, 118, 97, 116, 101]) ([.bytes [100, 111, 109, 97, 105, 110], .u64Le ((Int.fdiv ((Int.ofNat i_0)) (2))), .bytes [99, 111, 109, 112, 111, 110, 101, 110, 116], .u64Le (2)]) (w_1_0) w_14_0 ∧
  0 ≤ 0 ∧
  0 < 1 ∧
  1 ≤ 1 ∧
  (25) ≠ 0 ∧
  (25) ≠ 0 ∧
  0 ≤ (Int.fmod ((Int.ofNat i_4)) (25)) ∧
  (Int.fmod ((Int.ofNat i_4)) (25)) < (1 + (Int.fmod ((Int.ofNat i_4)) (25))) ∧
  (1 + (Int.fmod ((Int.ofNat i_4)) (25))) ≤ 25 ∧
  MxxRuntime.sliceMatrix w_14_0 0 1 (Int.fmod ((Int.ofNat i_4)) (25)) (1 + (Int.fmod ((Int.ofNat i_4)) (25))) w_15_0 ∧
  (2) ≠ 0 ∧
  MxxRuntime.hashSample (hashModel) ([114, 110, 115, 45, 98, 103, 103, 47, 114, 111, 111, 116, 45, 105, 110, 112, 117, 116, 47, 100, 105, 111, 50, 47, 111, 110, 101, 45, 112, 114, 105, 118, 97, 116, 101]) ([.bytes [100, 111, 109, 97, 105, 110], .u64Le ((Int.fdiv ((Int.ofNat i_0)) (2))), .bytes [99, 111, 109, 112, 111, 110, 101, 110, 116], .u64Le (3)]) (w_1_0) w_16_0 ∧
  0 ≤ 0 ∧
  0 < 1 ∧
  1 ≤ 1 ∧
  (25) ≠ 0 ∧
  (25) ≠ 0 ∧
  0 ≤ (Int.fmod ((Int.ofNat i_4)) (25)) ∧
  (Int.fmod ((Int.ofNat i_4)) (25)) < (1 + (Int.fmod ((Int.ofNat i_4)) (25))) ∧
  (1 + (Int.fmod ((Int.ofNat i_4)) (25))) ≤ 25 ∧
  MxxRuntime.sliceMatrix w_16_0 0 1 (Int.fmod ((Int.ofNat i_4)) (25)) (1 + (Int.fmod ((Int.ofNat i_4)) (25))) w_17_0 ∧
  0 ≤ w_4_0 ∧
  w_4_0 < 2 ∧
  2 = 2 ∧
  MxxRuntime.select w_4_0 [w_15_0, w_17_0] w_18_0 ∧
  MxxRuntime.gadgetDecomposeRuns backend 4096 25 w_18_0 w_19_0 ∧
  MxxRuntime.compactCenteredRebaseRuns 2048 w_19_0 w_20_0 ∧
  MxxRuntime.tensorRuns w_0_0 w_22_0 w_23_0

abbrev scope_925.constraints_0 (backend : MxxRuntime.BackendContext) (hashModel : MxxRuntime.HashModel) (i_0 : Nat) (i_4 : Nat) (w_1_0 : ByteArray) (w_2_0 : Int) (w_3_0 : mxxMat1) (w_4_0 : Int) (w_5_0 : mxxMat1) (w_6_0 : mxxMat3) (w_7_0 : mxxMat1) (w_8_0 : mxxMat3) (w_9_0 : mxxMat3) (w_10_0 : mxxMat4) : Prop :=
  0 ≤ ((Int.ofNat i_4)) ∧
  ((Int.ofNat i_4)) < 50 ∧
  (2) ≠ 0 ∧
  MxxRuntime.hashSample (hashModel) ([114, 110, 115, 45, 98, 103, 103, 47, 114, 111, 111, 116, 45, 105, 110, 112, 117, 116, 47, 100, 105, 111, 50, 47, 108, 97, 98, 101, 108, 45, 48]) ([.bytes [109, 101, 109, 98, 101, 114], .integer w_2_0, .bytes [100, 111, 109, 97, 105, 110], .u64Le ((Int.fdiv ((Int.ofNat i_0)) (2))), .bytes [99, 111, 109, 112, 111, 110, 101, 110, 116], .u64Le (0)]) (w_1_0) w_3_0 ∧
  (25) ≠ 0 ∧
  (2) ≠ 0 ∧
  MxxRuntime.hashSample (hashModel) ([114, 110, 115, 45, 98, 103, 103, 47, 114, 111, 111, 116, 45, 105, 110, 112, 117, 116, 47, 100, 105, 111, 50, 47, 111, 110, 101, 45, 112, 114, 105, 118, 97, 116, 101]) ([.bytes [100, 111, 109, 97, 105, 110], .u64Le ((Int.fdiv ((Int.ofNat i_0)) (2))), .bytes [99, 111, 109, 112, 111, 110, 101, 110, 116], .u64Le (0)]) (w_1_0) w_5_0 ∧
  0 ≤ 0 ∧
  0 < 1 ∧
  1 ≤ 1 ∧
  (25) ≠ 0 ∧
  (25) ≠ 0 ∧
  0 ≤ (Int.fmod ((Int.ofNat i_4)) (25)) ∧
  (Int.fmod ((Int.ofNat i_4)) (25)) < (1 + (Int.fmod ((Int.ofNat i_4)) (25))) ∧
  (1 + (Int.fmod ((Int.ofNat i_4)) (25))) ≤ 25 ∧
  MxxRuntime.sliceMatrix w_5_0 0 1 (Int.fmod ((Int.ofNat i_4)) (25)) (1 + (Int.fmod ((Int.ofNat i_4)) (25))) w_6_0 ∧
  (2) ≠ 0 ∧
  MxxRuntime.hashSample (hashModel) ([114, 110, 115, 45, 98, 103, 103, 47, 114, 111, 111, 116, 45, 105, 110, 112, 117, 116, 47, 100, 105, 111, 50, 47, 111, 110, 101, 45, 112, 114, 105, 118, 97, 116, 101]) ([.bytes [100, 111, 109, 97, 105, 110], .u64Le ((Int.fdiv ((Int.ofNat i_0)) (2))), .bytes [99, 111, 109, 112, 111, 110, 101, 110, 116], .u64Le (1)]) (w_1_0) w_7_0 ∧
  0 ≤ 0 ∧
  0 < 1 ∧
  1 ≤ 1 ∧
  (25) ≠ 0 ∧
  (25) ≠ 0 ∧
  0 ≤ (Int.fmod ((Int.ofNat i_4)) (25)) ∧
  (Int.fmod ((Int.ofNat i_4)) (25)) < (1 + (Int.fmod ((Int.ofNat i_4)) (25))) ∧
  (1 + (Int.fmod ((Int.ofNat i_4)) (25))) ≤ 25 ∧
  MxxRuntime.sliceMatrix w_7_0 0 1 (Int.fmod ((Int.ofNat i_4)) (25)) (1 + (Int.fmod ((Int.ofNat i_4)) (25))) w_8_0 ∧
  0 ≤ w_4_0 ∧
  w_4_0 < 2 ∧
  2 = 2 ∧
  MxxRuntime.select w_4_0 [w_6_0, w_8_0] w_9_0 ∧
  MxxRuntime.gadgetDecomposeRuns backend 4096 25 w_9_0 w_10_0

def scope_925 (backend : MxxRuntime.BackendContext) (hashModel : MxxRuntime.HashModel) (params : Params) (i_0 : Nat) (_ : Nat) (_ : Nat) (_ : Nat) (i_4 : Nat) (inputs : ByteArray × Int × Unit) (outputs : mxxMat2 × mxxMat2 × Unit) : Prop :=
  let _params := params
  let _backend := backend
  let w_1_0 : ByteArray := inputs.1
  let w_2_0 : Int := inputs.2.1
  let w_0_0 : mxxMat2 := (MxxRuntime.unitRow ((Int.ofNat i_4)) : mxxMat2)
  ∃ (w_3_0 : mxxMat1),
    let w_4_0 : Int := (Int.fdiv ((Int.ofNat i_4)) (25))
    ∃ (w_5_0 : mxxMat1),
      ∃ (w_6_0 : mxxMat3),
        ∃ (w_7_0 : mxxMat1),
          ∃ (w_8_0 : mxxMat3),
            ∃ (w_9_0 : mxxMat3),
              ∃ (w_10_0 : mxxMat4),
                ∃ (w_11_0 : mxxMat4),
                  let w_12_0 : mxxMat3 := MxxRuntime.matrixMul w_3_0 w_11_0
                  ∃ (w_13_0 : mxxMat1),
                    ∃ (w_14_0 : mxxMat1),
                      ∃ (w_15_0 : mxxMat3),
                        ∃ (w_16_0 : mxxMat1),
                          ∃ (w_17_0 : mxxMat3),
                            ∃ (w_18_0 : mxxMat3),
                              ∃ (w_19_0 : mxxMat4),
                                ∃ (w_20_0 : mxxMat4),
                                  let w_21_0 : mxxMat3 := MxxRuntime.matrixMul w_13_0 w_20_0
                                  let w_22_0 : mxxMat3 := MxxRuntime.matrixAdd w_12_0 w_21_0
                                  ∃ (w_23_0 : mxxMat2),
                                    ∃ (w_24_0 : mxxMat1),
                                      let w_25_0 : mxxMat3 := MxxRuntime.matrixMul w_24_0 w_11_0
                                      ∃ (w_26_0 : mxxMat1),
                                        let w_27_0 : mxxMat3 := MxxRuntime.matrixMul w_26_0 w_20_0
                                        let w_28_0 : mxxMat3 := MxxRuntime.matrixAdd w_25_0 w_27_0
                                        ∃ (w_29_0 : mxxMat2),
                                          scope_925.constraints_0 backend hashModel i_0 i_4 w_1_0 w_2_0 w_3_0 w_4_0 w_5_0 w_6_0 w_7_0 w_8_0 w_9_0 w_10_0 ∧
    scope_925.constraints_1 backend hashModel i_0 i_4 w_1_0 w_2_0 w_0_0 w_4_0 w_10_0 w_11_0 w_13_0 w_14_0 w_15_0 w_16_0 w_17_0 w_18_0 w_19_0 w_20_0 w_22_0 w_23_0 ∧
    scope_925.constraints_2 hashModel i_0 w_1_0 w_2_0 w_0_0 w_23_0 w_24_0 w_26_0 w_28_0 w_29_0 outputs

abbrev scope_1653.constraints_0 (w_1_0 : Fin 50 → mxxMat2) (w_8_0 : Fin 50 → mxxMat2) (w_4_0 : Int) (w_5_0 : mxxMat2) (w_6_0 : mxxMat2) (w_9_0 : mxxMat2) (w_10_0 : mxxMat2) (outputs : mxxMat2 × mxxMat2 × Unit) : Prop :=
  0 ≤ w_4_0 ∧
  w_4_0 < 50 ∧
  MxxRuntime.familyGetDynamic w_1_0 w_4_0 w_5_0 ∧
  0 ≤ w_4_0 ∧
  w_4_0 < 50 ∧
  MxxRuntime.familyGetDynamic w_8_0 w_4_0 w_9_0 ∧
  outputs = (w_6_0, (w_10_0, ()))

def scope_1653 (backend : MxxRuntime.BackendContext) (_ : MxxRuntime.HashModel) (params : Params) (_ : Nat) (_ : Nat) (_ : Nat) (_ : Nat) (i_4 : Nat) (inputs : mxxMat2 × mxxMat2 × (Fin 50 → mxxMat2) × (Fin 50 → mxxMat2) × Unit) (outputs : mxxMat2 × mxxMat2 × Unit) : Prop :=
  let _params := params
  let _backend := backend
  let w_0_0 : mxxMat2 := inputs.1
  let w_7_0 : mxxMat2 := inputs.2.1
  let w_1_0 : Fin 50 → mxxMat2 := inputs.2.2.1
  let w_8_0 : Fin 50 → mxxMat2 := inputs.2.2.2.1
  let w_2_0 : Int := (Int.ofNat i_4)
  let w_3_0 : Int := 2
  let w_4_0 : Int := (w_2_0 + w_3_0)
  ∃ (w_5_0 : mxxMat2),
    let w_6_0 : mxxMat2 := MxxRuntime.matrixAdd w_0_0 w_5_0
    ∃ (w_9_0 : mxxMat2),
      let w_10_0 : mxxMat2 := MxxRuntime.matrixAdd w_7_0 w_9_0
      scope_1653.constraints_0 w_1_0 w_8_0 w_4_0 w_5_0 w_6_0 w_9_0 w_10_0 outputs

abbrev scope_926.constraints_2 (backend : MxxRuntime.BackendContext) (i_4 : Nat) (w_13_0 : mxxMat1) (w_15_0 : mxxMat1) (w_0_0 : mxxMat2) (w_2_0 : Int) (w_9_0 : mxxMat4) (w_10_0 : mxxMat4) (w_14_0 : mxxMat3) (w_16_0 : mxxMat3) (w_17_0 : mxxMat3) (w_18_0 : mxxMat4) (w_19_0 : mxxMat4) (w_21_0 : mxxMat3) (w_22_0 : mxxMat2) (w_27_0 : mxxMat3) (w_28_0 : mxxMat2) (outputs : mxxMat2 × mxxMat2 × Unit) : Prop :=
  MxxRuntime.compactCenteredRebaseRuns 2048 w_9_0 w_10_0 ∧
  0 ≤ 0 ∧
  0 < 1 ∧
  1 ≤ 1 ∧
  (25) ≠ 0 ∧
  (25) ≠ 0 ∧
  0 ≤ (Int.fmod ((Int.ofNat i_4)) (25)) ∧
  (Int.fmod ((Int.ofNat i_4)) (25)) < (1 + (Int.fmod ((Int.ofNat i_4)) (25))) ∧
  (1 + (Int.fmod ((Int.ofNat i_4)) (25))) ≤ 25 ∧
  MxxRuntime.sliceMatrix w_13_0 0 1 (Int.fmod ((Int.ofNat i_4)) (25)) (1 + (Int.fmod ((Int.ofNat i_4)) (25))) w_14_0 ∧
  0 ≤ 0 ∧
  0 < 1 ∧
  1 ≤ 1 ∧
  (25) ≠ 0 ∧
  (25) ≠ 0 ∧
  0 ≤ (Int.fmod ((Int.ofNat i_4)) (25)) ∧
  (Int.fmod ((Int.ofNat i_4)) (25)) < (1 + (Int.fmod ((Int.ofNat i_4)) (25))) ∧
  (1 + (Int.fmod ((Int.ofNat i_4)) (25))) ≤ 25 ∧
  MxxRuntime.sliceMatrix w_15_0 0 1 (Int.fmod ((Int.ofNat i_4)) (25)) (1 + (Int.fmod ((Int.ofNat i_4)) (25))) w_16_0 ∧
  0 ≤ w_2_0 ∧
  w_2_0 < 2 ∧
  2 = 2 ∧
  MxxRuntime.select w_2_0 [w_14_0, w_16_0] w_17_0 ∧
  MxxRuntime.gadgetDecomposeRuns backend 4096 25 w_17_0 w_18_0 ∧
  MxxRuntime.compactCenteredRebaseRuns 2048 w_18_0 w_19_0 ∧
  MxxRuntime.tensorRuns w_0_0 w_21_0 w_22_0 ∧
  MxxRuntime.tensorRuns w_0_0 w_27_0 w_28_0 ∧
  outputs = (w_22_0, (w_28_0, ()))

abbrev scope_926.constraints_1 (backend : MxxRuntime.BackendContext) (hashModel : MxxRuntime.HashModel) (i_0 : Nat) (i_1 : Nat) (i_2 : Nat) (i_3 : Nat) (i_4 : Nat) (w_3_0 : ByteArray) (w_2_0 : Int) (w_5_0 : mxxMat3) (w_6_0 : mxxMat1) (w_7_0 : mxxMat3) (w_8_0 : mxxMat3) (w_9_0 : mxxMat4) : Prop :=
  (1100) ≠ 0 ∧
  (5) ≠ 0 ∧
  (25) ≠ 0 ∧
  (1100) ≠ 0 ∧
  (5) ≠ 0 ∧
  (25) ≠ 0 ∧
  (8800) ≠ 0 ∧
  (1100) ≠ 0 ∧
  (1100) ≠ 0 ∧
  (5) ≠ 0 ∧
  (25) ≠ 0 ∧
  (1100) ≠ 0 ∧
  (5) ≠ 0 ∧
  (25) ≠ 0 ∧
  (8800) ≠ 0 ∧
  (2) ≠ 0 ∧
  (2) ≠ 0 ∧
  MxxRuntime.hashSample (hashModel) ([114, 110, 115, 45, 98, 103, 103, 47, 114, 104, 115, 47, 82, 104, 115, 73, 100, 40, 51, 41, 47, 48, 47, 49]) ([.bytes [112, 97, 114, 97, 109, 101, 116, 101, 114, 115], .decimal (mxxNat4), .bytes [112, 114, 111, 103, 114, 97, 109], .decimal (mxxNat6), .bytes [109, 101, 109, 98, 101, 114], .integer ((((1 + (Int.ofNat i_3)) + (2 * (Int.fdiv (((((1 + (Int.ofNat i_2)) + (1000 * (Int.fdiv (8800) (1100)))) + ((25 * (Int.fdiv (8800) (1100))) * (Int.fdiv ((Int.fdiv ((Int.ofNat i_1)) (5))) (25)))) + ((Int.fdiv (8800) (1100)) * (Int.fmod ((Int.fdiv ((Int.ofNat i_1)) (5))) (25))))) (8800)))) + (2 * (Int.fmod (((((1 + (Int.ofNat i_2)) + (1000 * (Int.fdiv (8800) (1100)))) + ((25 * (Int.fdiv (8800) (1100))) * (Int.fdiv ((Int.fdiv ((Int.ofNat i_1)) (5))) (25)))) + ((Int.fdiv (8800) (1100)) * (Int.fmod ((Int.fdiv ((Int.ofNat i_1)) (5))) (25))))) (8800))))), .bytes [100, 111, 109, 97, 105, 110], .u64Le ((Int.fdiv ((Int.ofNat i_0)) (2))), .u64Le ((Int.fmod ((Int.ofNat i_0)) (2))), .bytes [99, 111, 109, 112, 111, 110, 101, 110, 116], .u64Le (1)]) (w_3_0) w_6_0 ∧
  0 ≤ 0 ∧
  0 < 1 ∧
  1 ≤ 1 ∧
  (25) ≠ 0 ∧
  (25) ≠ 0 ∧
  0 ≤ (Int.fmod ((Int.ofNat i_4)) (25)) ∧
  (Int.fmod ((Int.ofNat i_4)) (25)) < (1 + (Int.fmod ((Int.ofNat i_4)) (25))) ∧
  (1 + (Int.fmod ((Int.ofNat i_4)) (25))) ≤ 25 ∧
  MxxRuntime.sliceMatrix w_6_0 0 1 (Int.fmod ((Int.ofNat i_4)) (25)) (1 + (Int.fmod ((Int.ofNat i_4)) (25))) w_7_0 ∧
  0 ≤ w_2_0 ∧
  w_2_0 < 2 ∧
  2 = 2 ∧
  MxxRuntime.select w_2_0 [w_5_0, w_7_0] w_8_0 ∧
  MxxRuntime.gadgetDecomposeRuns backend 4096 25 w_8_0 w_9_0

abbrev scope_926.constraints_0 (hashModel : MxxRuntime.HashModel) (i_0 : Nat) (i_1 : Nat) (i_2 : Nat) (i_3 : Nat) (i_4 : Nat) (w_3_0 : ByteArray) (w_4_0 : mxxMat1) (w_5_0 : mxxMat3) : Prop :=
  0 ≤ ((Int.ofNat i_4)) ∧
  ((Int.ofNat i_4)) < 50 ∧
  (25) ≠ 0 ∧
  (1100) ≠ 0 ∧
  (1100) ≠ 0 ∧
  (5) ≠ 0 ∧
  (25) ≠ 0 ∧
  (1100) ≠ 0 ∧
  (5) ≠ 0 ∧
  (25) ≠ 0 ∧
  (8800) ≠ 0 ∧
  (1100) ≠ 0 ∧
  (1100) ≠ 0 ∧
  (5) ≠ 0 ∧
  (25) ≠ 0 ∧
  (1100) ≠ 0 ∧
  (5) ≠ 0 ∧
  (25) ≠ 0 ∧
  (8800) ≠ 0 ∧
  (2) ≠ 0 ∧
  (2) ≠ 0 ∧
  MxxRuntime.hashSample (hashModel) ([114, 110, 115, 45, 98, 103, 103, 47, 114, 104, 115, 47, 82, 104, 115, 73, 100, 40, 51, 41, 47, 48, 47, 49]) ([.bytes [112, 97, 114, 97, 109, 101, 116, 101, 114, 115], .decimal (mxxNat4), .bytes [112, 114, 111, 103, 114, 97, 109], .decimal (mxxNat6), .bytes [109, 101, 109, 98, 101, 114], .integer ((((1 + (Int.ofNat i_3)) + (2 * (Int.fdiv (((((1 + (Int.ofNat i_2)) + (1000 * (Int.fdiv (8800) (1100)))) + ((25 * (Int.fdiv (8800) (1100))) * (Int.fdiv ((Int.fdiv ((Int.ofNat i_1)) (5))) (25)))) + ((Int.fdiv (8800) (1100)) * (Int.fmod ((Int.fdiv ((Int.ofNat i_1)) (5))) (25))))) (8800)))) + (2 * (Int.fmod (((((1 + (Int.ofNat i_2)) + (1000 * (Int.fdiv (8800) (1100)))) + ((25 * (Int.fdiv (8800) (1100))) * (Int.fdiv ((Int.fdiv ((Int.ofNat i_1)) (5))) (25)))) + ((Int.fdiv (8800) (1100)) * (Int.fmod ((Int.fdiv ((Int.ofNat i_1)) (5))) (25))))) (8800))))), .bytes [100, 111, 109, 97, 105, 110], .u64Le ((Int.fdiv ((Int.ofNat i_0)) (2))), .u64Le ((Int.fmod ((Int.ofNat i_0)) (2))), .bytes [99, 111, 109, 112, 111, 110, 101, 110, 116], .u64Le (0)]) (w_3_0) w_4_0 ∧
  0 ≤ 0 ∧
  0 < 1 ∧
  1 ≤ 1 ∧
  (25) ≠ 0 ∧
  (25) ≠ 0 ∧
  0 ≤ (Int.fmod ((Int.ofNat i_4)) (25)) ∧
  (Int.fmod ((Int.ofNat i_4)) (25)) < (1 + (Int.fmod ((Int.ofNat i_4)) (25))) ∧
  (1 + (Int.fmod ((Int.ofNat i_4)) (25))) ≤ 25 ∧
  MxxRuntime.sliceMatrix w_4_0 0 1 (Int.fmod ((Int.ofNat i_4)) (25)) (1 + (Int.fmod ((Int.ofNat i_4)) (25))) w_5_0 ∧
  (1100) ≠ 0

def scope_926 (backend : MxxRuntime.BackendContext) (hashModel : MxxRuntime.HashModel) (params : Params) (i_0 : Nat) (i_1 : Nat) (i_2 : Nat) (i_3 : Nat) (i_4 : Nat) (inputs : mxxMat1 × ByteArray × mxxMat1 × mxxMat1 × mxxMat1 × mxxMat1 × mxxMat1 × Unit) (outputs : mxxMat2 × mxxMat2 × Unit) : Prop :=
  let _params := params
  let _backend := backend
  let w_1_0 : mxxMat1 := inputs.1
  let w_3_0 : ByteArray := inputs.2.1
  let w_12_0 : mxxMat1 := inputs.2.2.1
  let w_13_0 : mxxMat1 := inputs.2.2.2.1
  let w_15_0 : mxxMat1 := inputs.2.2.2.2.1
  let w_23_0 : mxxMat1 := inputs.2.2.2.2.2.1
  let w_25_0 : mxxMat1 := inputs.2.2.2.2.2.2.1
  let w_0_0 : mxxMat2 := (MxxRuntime.unitRow ((Int.ofNat i_4)) : mxxMat2)
  let w_2_0 : Int := (Int.fdiv ((Int.ofNat i_4)) (25))
  ∃ (w_4_0 : mxxMat1),
    ∃ (w_5_0 : mxxMat3),
      ∃ (w_6_0 : mxxMat1),
        ∃ (w_7_0 : mxxMat3),
          ∃ (w_8_0 : mxxMat3),
            ∃ (w_9_0 : mxxMat4),
              ∃ (w_10_0 : mxxMat4),
                let w_11_0 : mxxMat3 := MxxRuntime.matrixMul w_1_0 w_10_0
                ∃ (w_14_0 : mxxMat3),
                  ∃ (w_16_0 : mxxMat3),
                    ∃ (w_17_0 : mxxMat3),
                      ∃ (w_18_0 : mxxMat4),
                        ∃ (w_19_0 : mxxMat4),
                          let w_20_0 : mxxMat3 := MxxRuntime.matrixMul w_12_0 w_19_0
                          let w_21_0 : mxxMat3 := MxxRuntime.matrixAdd w_11_0 w_20_0
                          ∃ (w_22_0 : mxxMat2),
                            let w_24_0 : mxxMat3 := MxxRuntime.matrixMul w_23_0 w_10_0
                            let w_26_0 : mxxMat3 := MxxRuntime.matrixMul w_25_0 w_19_0
                            let w_27_0 : mxxMat3 := MxxRuntime.matrixAdd w_24_0 w_26_0
                            ∃ (w_28_0 : mxxMat2),
                              scope_926.constraints_0 hashModel i_0 i_1 i_2 i_3 i_4 w_3_0 w_4_0 w_5_0 ∧
    scope_926.constraints_1 backend hashModel i_0 i_1 i_2 i_3 i_4 w_3_0 w_2_0 w_5_0 w_6_0 w_7_0 w_8_0 w_9_0 ∧
    scope_926.constraints_2 backend i_4 w_13_0 w_15_0 w_0_0 w_2_0 w_9_0 w_10_0 w_14_0 w_16_0 w_17_0 w_18_0 w_19_0 w_21_0 w_22_0 w_27_0 w_28_0 outputs

abbrev scope_1654.constraints_0 (w_1_0 : Fin 50 → mxxMat2) (w_8_0 : Fin 50 → mxxMat2) (w_4_0 : Int) (w_5_0 : mxxMat2) (w_6_0 : mxxMat2) (w_9_0 : mxxMat2) (w_10_0 : mxxMat2) (outputs : mxxMat2 × mxxMat2 × Unit) : Prop :=
  0 ≤ w_4_0 ∧
  w_4_0 < 50 ∧
  MxxRuntime.familyGetDynamic w_1_0 w_4_0 w_5_0 ∧
  0 ≤ w_4_0 ∧
  w_4_0 < 50 ∧
  MxxRuntime.familyGetDynamic w_8_0 w_4_0 w_9_0 ∧
  outputs = (w_6_0, (w_10_0, ()))

def scope_1654 (backend : MxxRuntime.BackendContext) (_ : MxxRuntime.HashModel) (params : Params) (_ : Nat) (_ : Nat) (_ : Nat) (_ : Nat) (i_4 : Nat) (inputs : mxxMat2 × mxxMat2 × (Fin 50 → mxxMat2) × (Fin 50 → mxxMat2) × Unit) (outputs : mxxMat2 × mxxMat2 × Unit) : Prop :=
  let _params := params
  let _backend := backend
  let w_0_0 : mxxMat2 := inputs.1
  let w_7_0 : mxxMat2 := inputs.2.1
  let w_1_0 : Fin 50 → mxxMat2 := inputs.2.2.1
  let w_8_0 : Fin 50 → mxxMat2 := inputs.2.2.2.1
  let w_2_0 : Int := (Int.ofNat i_4)
  let w_3_0 : Int := 2
  let w_4_0 : Int := (w_2_0 + w_3_0)
  ∃ (w_5_0 : mxxMat2),
    let w_6_0 : mxxMat2 := MxxRuntime.matrixAdd w_0_0 w_5_0
    ∃ (w_9_0 : mxxMat2),
      let w_10_0 : mxxMat2 := MxxRuntime.matrixAdd w_7_0 w_9_0
      scope_1654.constraints_0 w_1_0 w_8_0 w_4_0 w_5_0 w_6_0 w_9_0 w_10_0 outputs

set_option genInjectivity false in
set_option genSizeOf false in
structure scope_1536.Witness where
  w_6_0 : Int
  w_7_0 : Fin 50 → mxxMat2
  w_7_1 : Fin 50 → mxxMat2
  w_8_0 : mxxMat2
  w_9_0 : mxxMat2
  w_11_0 : mxxMat2
  w_12_0 : mxxMat2
  w_14_0 : mxxMat2
  w_14_1 : mxxMat2
  w_15_0 : mxxMat1
  w_17_0 : mxxMat1
  w_20_0 : mxxMat1
  w_22_0 : mxxMat1
  w_23_0 : mxxMat1
  w_24_0 : mxxMat1
  w_25_0 : Fin 50 → mxxMat2
  w_25_1 : Fin 50 → mxxMat2
  w_26_0 : mxxMat2
  w_27_0 : mxxMat2
  w_29_0 : mxxMat2
  w_30_0 : mxxMat2
  w_32_0 : mxxMat2
  w_32_1 : mxxMat2
  w_33_0 : mxxMat1
  w_36_0 : mxxMat1
  w_39_0 : mxxMat1
  w_42_0 : mxxMat1

abbrev scope_1536.constraints_3 (w_32_0 : mxxMat2) (w_32_1 : mxxMat2) (w_34_0 : mxxMat1) (w_36_0 : mxxMat1) (w_37_0 : mxxMat1) (w_39_0 : mxxMat1) (w_40_0 : mxxMat1) (w_42_0 : mxxMat1) (w_43_0 : mxxMat1) (outputs : mxxMat1 × mxxMat1 × mxxMat1 × mxxMat1 × Unit) : Prop :=
  25 < 50 ∧
  50 ≤ 50 ∧
  MxxRuntime.sliceMatrix w_32_0 0 1 25 50 w_36_0 ∧
  0 ≤ 0 ∧
  0 < 1 ∧
  1 ≤ 1 ∧
  0 ≤ 0 ∧
  0 < 25 ∧
  25 ≤ 50 ∧
  MxxRuntime.sliceMatrix w_32_1 0 1 0 25 w_39_0 ∧
  0 ≤ 0 ∧
  0 < 1 ∧
  1 ≤ 1 ∧
  0 ≤ 25 ∧
  25 < 50 ∧
  50 ≤ 50 ∧
  MxxRuntime.sliceMatrix w_32_1 0 1 25 50 w_42_0 ∧
  outputs = (w_34_0, (w_37_0, (w_40_0, (w_43_0, ()))))

abbrev scope_1536.constraints_2 (backend : MxxRuntime.BackendContext) (hashModel : MxxRuntime.HashModel) (params : Params) (i_0 : Nat) (i_1 : Nat) (i_2 : Nat) (i_3 : Nat) (w_16_0 : ByteArray) (w_14_1 : mxxMat2) (w_15_0 : mxxMat1) (w_17_0 : mxxMat1) (w_20_0 : mxxMat1) (w_22_0 : mxxMat1) (w_23_0 : mxxMat1) (w_24_0 : mxxMat1) (w_25_0 : Fin 50 → mxxMat2) (w_25_1 : Fin 50 → mxxMat2) (w_26_0 : mxxMat2) (w_27_0 : mxxMat2) (w_28_0 : mxxMat2) (w_29_0 : mxxMat2) (w_30_0 : mxxMat2) (w_31_0 : mxxMat2) (w_32_0 : mxxMat2) (w_32_1 : mxxMat2) (w_33_0 : mxxMat1) : Prop :=
  0 < 1 ∧
  1 ≤ 1 ∧
  0 ≤ 0 ∧
  0 < 25 ∧
  25 ≤ 50 ∧
  MxxRuntime.sliceMatrix w_14_1 0 1 0 25 w_23_0 ∧
  0 ≤ 0 ∧
  0 < 1 ∧
  1 ≤ 1 ∧
  0 ≤ 25 ∧
  25 < 50 ∧
  50 ≤ 50 ∧
  MxxRuntime.sliceMatrix w_14_1 0 1 25 50 w_24_0 ∧
  (50) = 50 ∧
  (∀ i : Fin 50, scope_926 backend hashModel params i_0 i_1 i_2 i_3 i (w_15_0, (w_16_0, (w_17_0, (w_20_0, (w_22_0, (w_23_0, (w_24_0, ()))))))) ((w_25_0 i), ((w_25_1 i), ()))) ∧
  MxxRuntime.familyGetStatic w_25_0 (0) w_26_0 ∧
  MxxRuntime.familyGetStatic w_25_0 (1) w_27_0 ∧
  MxxRuntime.familyGetStatic w_25_1 (0) w_29_0 ∧
  MxxRuntime.familyGetStatic w_25_1 (1) w_30_0 ∧
  0 ≤ (48) ∧
  MxxIR.IterRuns (fun (i : Nat) (current next : mxxMat2 × mxxMat2 × Unit) => scope_1654 backend hashModel params i_0 i_1 i_2 i_3 i (current.1, (current.2.1, (w_25_0, (w_25_1, ())))) next) (Int.toNat (48)) (w_28_0, (w_31_0, ())) (w_32_0, (w_32_1, ())) ∧
  0 ≤ 0 ∧
  0 < 1 ∧
  1 ≤ 1 ∧
  0 ≤ 0 ∧
  0 < 25 ∧
  25 ≤ 50 ∧
  MxxRuntime.sliceMatrix w_32_0 0 1 0 25 w_33_0 ∧
  0 ≤ 0 ∧
  0 < 1 ∧
  1 ≤ 1 ∧
  0 ≤ 25

abbrev scope_1536.constraints_1 (w_18_0 : Fin 17600 → mxxMat1) (w_21_0 : Fin 17600 → mxxMat1) (w_14_0 : mxxMat2) (w_15_0 : mxxMat1) (w_17_0 : mxxMat1) (w_19_0 : Int) (w_20_0 : mxxMat1) (w_22_0 : mxxMat1) : Prop :=
  25 ≤ 50 ∧
  MxxRuntime.sliceMatrix w_14_0 0 1 0 25 w_15_0 ∧
  0 ≤ 0 ∧
  0 < 1 ∧
  1 ≤ 1 ∧
  0 ≤ 25 ∧
  25 < 50 ∧
  50 ≤ 50 ∧
  MxxRuntime.sliceMatrix w_14_0 0 1 25 50 w_17_0 ∧
  (1100) ≠ 0 ∧
  (1100) ≠ 0 ∧
  (5) ≠ 0 ∧
  (25) ≠ 0 ∧
  (1100) ≠ 0 ∧
  (5) ≠ 0 ∧
  (25) ≠ 0 ∧
  (8800) ≠ 0 ∧
  (1100) ≠ 0 ∧
  (1100) ≠ 0 ∧
  (5) ≠ 0 ∧
  (25) ≠ 0 ∧
  (1100) ≠ 0 ∧
  (5) ≠ 0 ∧
  (25) ≠ 0 ∧
  (8800) ≠ 0 ∧
  0 ≤ w_19_0 ∧
  w_19_0 < 17600 ∧
  MxxRuntime.familyGetDynamic w_18_0 w_19_0 w_20_0 ∧
  0 ≤ w_19_0 ∧
  w_19_0 < 17600 ∧
  MxxRuntime.familyGetDynamic w_21_0 w_19_0 w_22_0 ∧
  0 ≤ 0

abbrev scope_1536.constraints_0 (backend : MxxRuntime.BackendContext) (hashModel : MxxRuntime.HashModel) (params : Params) (i_0 : Nat) (i_1 : Nat) (i_2 : Nat) (i_3 : Nat) (w_1_0 : ByteArray) (w_2_0 : Fin 35200 → Int) (w_5_0 : Int) (w_6_0 : Int) (w_7_0 : Fin 50 → mxxMat2) (w_7_1 : Fin 50 → mxxMat2) (w_8_0 : mxxMat2) (w_9_0 : mxxMat2) (w_10_0 : mxxMat2) (w_11_0 : mxxMat2) (w_12_0 : mxxMat2) (w_13_0 : mxxMat2) (w_14_0 : mxxMat2) (w_14_1 : mxxMat2) : Prop :=
  (1100) ≠ 0 ∧
  (1100) ≠ 0 ∧
  (5) ≠ 0 ∧
  (25) ≠ 0 ∧
  (1100) ≠ 0 ∧
  (5) ≠ 0 ∧
  (25) ≠ 0 ∧
  (8800) ≠ 0 ∧
  (1100) ≠ 0 ∧
  (1100) ≠ 0 ∧
  (5) ≠ 0 ∧
  (25) ≠ 0 ∧
  (1100) ≠ 0 ∧
  (5) ≠ 0 ∧
  (25) ≠ 0 ∧
  (8800) ≠ 0 ∧
  0 ≤ w_5_0 ∧
  w_5_0 < 35200 ∧
  MxxRuntime.familyGetDynamic w_2_0 w_5_0 w_6_0 ∧
  (50) = 50 ∧
  (∀ i : Fin 50, scope_925 backend hashModel params i_0 i_1 i_2 i_3 i (w_1_0, (w_6_0, ())) ((w_7_0 i), ((w_7_1 i), ()))) ∧
  MxxRuntime.familyGetStatic w_7_0 (0) w_8_0 ∧
  MxxRuntime.familyGetStatic w_7_0 (1) w_9_0 ∧
  MxxRuntime.familyGetStatic w_7_1 (0) w_11_0 ∧
  MxxRuntime.familyGetStatic w_7_1 (1) w_12_0 ∧
  0 ≤ (48) ∧
  MxxIR.IterRuns (fun (i : Nat) (current next : mxxMat2 × mxxMat2 × Unit) => scope_1653 backend hashModel params i_0 i_1 i_2 i_3 i (current.1, (current.2.1, (w_7_0, (w_7_1, ())))) next) (Int.toNat (48)) (w_10_0, (w_13_0, ())) (w_14_0, (w_14_1, ())) ∧
  0 ≤ 0 ∧
  0 < 1 ∧
  1 ≤ 1 ∧
  0 ≤ 0 ∧
  0 < 25

abbrev scope_1536.body (backend : MxxRuntime.BackendContext) (hashModel : MxxRuntime.HashModel) (params : Params) (i_0 : Nat) (i_1 : Nat) (i_2 : Nat) (i_3 : Nat) (inputs : mxxMat1 × mxxMat1 × mxxMat1 × mxxMat1 × ByteArray × (Fin 35200 → Int) × Int × ByteArray × (Fin 17600 → mxxMat1) × (Fin 17600 → mxxMat1) × Unit) (outputs : mxxMat1 × mxxMat1 × mxxMat1 × mxxMat1 × Unit) (witness : scope_1536.Witness) : Prop :=
  let _params := params
  let _backend := backend
  let w_0_0 : mxxMat1 := inputs.1
  let w_35_0 : mxxMat1 := inputs.2.1
  let w_38_0 : mxxMat1 := inputs.2.2.1
  let w_41_0 : mxxMat1 := inputs.2.2.2.1
  let w_1_0 : ByteArray := inputs.2.2.2.2.1
  let w_2_0 : Fin 35200 → Int := inputs.2.2.2.2.2.1
  let w_3_0 : Int := inputs.2.2.2.2.2.2.1
  let w_16_0 : ByteArray := inputs.2.2.2.2.2.2.2.1
  let w_18_0 : Fin 17600 → mxxMat1 := inputs.2.2.2.2.2.2.2.2.1
  let w_21_0 : Fin 17600 → mxxMat1 := inputs.2.2.2.2.2.2.2.2.2.1
  let w_4_0 : Int := (((1 + (Int.ofNat i_3)) + (2 * (Int.fdiv (((((1 + (Int.ofNat i_2)) + (1000 * (Int.fdiv (8800) (1100)))) + ((25 * (Int.fdiv (8800) (1100))) * (Int.fdiv ((Int.fdiv ((Int.ofNat i_1)) (5))) (25)))) + ((Int.fdiv (8800) (1100)) * (Int.fmod ((Int.fdiv ((Int.ofNat i_1)) (5))) (25))))) (8800)))) + (2 * (Int.fmod (((((1 + (Int.ofNat i_2)) + (1000 * (Int.fdiv (8800) (1100)))) + ((25 * (Int.fdiv (8800) (1100))) * (Int.fdiv ((Int.fdiv ((Int.ofNat i_1)) (5))) (25)))) + ((Int.fdiv (8800) (1100)) * (Int.fmod ((Int.fdiv ((Int.ofNat i_1)) (5))) (25))))) (8800))))
  let w_5_0 : Int := (w_3_0 + w_4_0)
  let w_6_0 := witness.w_6_0
  let w_7_0 := witness.w_7_0
  let w_7_1 := witness.w_7_1
  let w_8_0 := witness.w_8_0
  let w_9_0 := witness.w_9_0
  let w_10_0 : mxxMat2 := MxxRuntime.matrixAdd w_8_0 w_9_0
  let w_11_0 := witness.w_11_0
  let w_12_0 := witness.w_12_0
  let w_13_0 : mxxMat2 := MxxRuntime.matrixAdd w_11_0 w_12_0
  let w_14_0 := witness.w_14_0
  let w_14_1 := witness.w_14_1
  let w_15_0 := witness.w_15_0
  let w_17_0 := witness.w_17_0
  let w_19_0 : Int := (((1 + (Int.ofNat i_3)) + (2 * (Int.fdiv (((((1 + (Int.ofNat i_2)) + (1000 * (Int.fdiv (8800) (1100)))) + ((25 * (Int.fdiv (8800) (1100))) * (Int.fdiv ((Int.fdiv ((Int.ofNat i_1)) (5))) (25)))) + ((Int.fdiv (8800) (1100)) * (Int.fmod ((Int.fdiv ((Int.ofNat i_1)) (5))) (25))))) (8800)))) + (2 * (Int.fmod (((((1 + (Int.ofNat i_2)) + (1000 * (Int.fdiv (8800) (1100)))) + ((25 * (Int.fdiv (8800) (1100))) * (Int.fdiv ((Int.fdiv ((Int.ofNat i_1)) (5))) (25)))) + ((Int.fdiv (8800) (1100)) * (Int.fmod ((Int.fdiv ((Int.ofNat i_1)) (5))) (25))))) (8800))))
  let w_20_0 := witness.w_20_0
  let w_22_0 := witness.w_22_0
  let w_23_0 := witness.w_23_0
  let w_24_0 := witness.w_24_0
  let w_25_0 := witness.w_25_0
  let w_25_1 := witness.w_25_1
  let w_26_0 := witness.w_26_0
  let w_27_0 := witness.w_27_0
  let w_28_0 : mxxMat2 := MxxRuntime.matrixAdd w_26_0 w_27_0
  let w_29_0 := witness.w_29_0
  let w_30_0 := witness.w_30_0
  let w_31_0 : mxxMat2 := MxxRuntime.matrixAdd w_29_0 w_30_0
  let w_32_0 := witness.w_32_0
  let w_32_1 := witness.w_32_1
  let w_33_0 := witness.w_33_0
  let w_34_0 : mxxMat1 := MxxRuntime.matrixAdd w_0_0 w_33_0
  let w_36_0 := witness.w_36_0
  let w_37_0 : mxxMat1 := MxxRuntime.matrixAdd w_35_0 w_36_0
  let w_39_0 := witness.w_39_0
  let w_40_0 : mxxMat1 := MxxRuntime.matrixAdd w_38_0 w_39_0
  let w_42_0 := witness.w_42_0
  let w_43_0 : mxxMat1 := MxxRuntime.matrixAdd w_41_0 w_42_0
  scope_1536.constraints_0 backend hashModel params i_0 i_1 i_2 i_3 w_1_0 w_2_0 w_5_0 w_6_0 w_7_0 w_7_1 w_8_0 w_9_0 w_10_0 w_11_0 w_12_0 w_13_0 w_14_0 w_14_1 ∧
    scope_1536.constraints_1 w_18_0 w_21_0 w_14_0 w_15_0 w_17_0 w_19_0 w_20_0 w_22_0 ∧
    scope_1536.constraints_2 backend hashModel params i_0 i_1 i_2 i_3 w_16_0 w_14_1 w_15_0 w_17_0 w_20_0 w_22_0 w_23_0 w_24_0 w_25_0 w_25_1 w_26_0 w_27_0 w_28_0 w_29_0 w_30_0 w_31_0 w_32_0 w_32_1 w_33_0 ∧
    scope_1536.constraints_3 w_32_0 w_32_1 w_34_0 w_36_0 w_37_0 w_39_0 w_40_0 w_42_0 w_43_0 outputs

def scope_1536 (backend : MxxRuntime.BackendContext) (hashModel : MxxRuntime.HashModel) (params : Params) (i_0 : Nat) (i_1 : Nat) (i_2 : Nat) (i_3 : Nat) (inputs : mxxMat1 × mxxMat1 × mxxMat1 × mxxMat1 × ByteArray × (Fin 35200 → Int) × Int × ByteArray × (Fin 17600 → mxxMat1) × (Fin 17600 → mxxMat1) × Unit) (outputs : mxxMat1 × mxxMat1 × mxxMat1 × mxxMat1 × Unit) : Prop :=
  ∃ witness : scope_1536.Witness,
    scope_1536.body backend hashModel params i_0 i_1 i_2 i_3 inputs outputs witness

abbrev scope_815.constraints_1 (backend : MxxRuntime.BackendContext) (hashModel : MxxRuntime.HashModel) (i_0 : Nat) (i_3 : Nat) (w_1_0 : ByteArray) (w_2_0 : Int) (w_14_0 : mxxMat1) (w_16_0 : mxxMat1) (w_0_0 : mxxMat2) (w_4_0 : Int) (w_15_0 : mxxMat3) (w_17_0 : mxxMat3) (w_18_0 : mxxMat3) (w_19_0 : mxxMat4) (w_20_0 : mxxMat4) (w_22_0 : mxxMat3) (w_23_0 : mxxMat2) (w_24_0 : mxxMat1) (w_26_0 : mxxMat1) (w_28_0 : mxxMat3) (w_29_0 : mxxMat2) (outputs : mxxMat2 × mxxMat2 × Unit) : Prop :=
  0 < 1 ∧
  1 ≤ 1 ∧
  (25) ≠ 0 ∧
  (25) ≠ 0 ∧
  0 ≤ (Int.fmod ((Int.ofNat i_3)) (25)) ∧
  (Int.fmod ((Int.ofNat i_3)) (25)) < (1 + (Int.fmod ((Int.ofNat i_3)) (25))) ∧
  (1 + (Int.fmod ((Int.ofNat i_3)) (25))) ≤ 25 ∧
  MxxRuntime.sliceMatrix w_14_0 0 1 (Int.fmod ((Int.ofNat i_3)) (25)) (1 + (Int.fmod ((Int.ofNat i_3)) (25))) w_15_0 ∧
  0 ≤ 0 ∧
  0 < 1 ∧
  1 ≤ 1 ∧
  (25) ≠ 0 ∧
  (25) ≠ 0 ∧
  0 ≤ (Int.fmod ((Int.ofNat i_3)) (25)) ∧
  (Int.fmod ((Int.ofNat i_3)) (25)) < (1 + (Int.fmod ((Int.ofNat i_3)) (25))) ∧
  (1 + (Int.fmod ((Int.ofNat i_3)) (25))) ≤ 25 ∧
  MxxRuntime.sliceMatrix w_16_0 0 1 (Int.fmod ((Int.ofNat i_3)) (25)) (1 + (Int.fmod ((Int.ofNat i_3)) (25))) w_17_0 ∧
  0 ≤ w_4_0 ∧
  w_4_0 < 2 ∧
  2 = 2 ∧
  MxxRuntime.select w_4_0 [w_15_0, w_17_0] w_18_0 ∧
  MxxRuntime.gadgetDecomposeRuns backend 4096 25 w_18_0 w_19_0 ∧
  MxxRuntime.compactCenteredRebaseRuns 2048 w_19_0 w_20_0 ∧
  MxxRuntime.tensorRuns w_0_0 w_22_0 w_23_0 ∧
  (2) ≠ 0 ∧
  MxxRuntime.hashSample (hashModel) ([114, 110, 115, 45, 98, 103, 103, 47, 114, 111, 111, 116, 45, 105, 110, 112, 117, 116, 47, 100, 105, 111, 50, 47, 108, 97, 98, 101, 108, 45, 48]) ([.bytes [109, 101, 109, 98, 101, 114], .integer w_2_0, .bytes [100, 111, 109, 97, 105, 110], .u64Le ((Int.fdiv ((Int.ofNat i_0)) (2))), .bytes [99, 111, 109, 112, 111, 110, 101, 110, 116], .u64Le (2)]) (w_1_0) w_24_0 ∧
  (2) ≠ 0 ∧
  MxxRuntime.hashSample (hashModel) ([114, 110, 115, 45, 98, 103, 103, 47, 114, 111, 111, 116, 45, 105, 110, 112, 117, 116, 47, 100, 105, 111, 50, 47, 108, 97, 98, 101, 108, 45, 48]) ([.bytes [109, 101, 109, 98, 101, 114], .integer w_2_0, .bytes [100, 111, 109, 97, 105, 110], .u64Le ((Int.fdiv ((Int.ofNat i_0)) (2))), .bytes [99, 111, 109, 112, 111, 110, 101, 110, 116], .u64Le (3)]) (w_1_0) w_26_0 ∧
  MxxRuntime.tensorRuns w_0_0 w_28_0 w_29_0 ∧
  outputs = (w_23_0, (w_29_0, ()))

abbrev scope_815.constraints_0 (backend : MxxRuntime.BackendContext) (hashModel : MxxRuntime.HashModel) (i_0 : Nat) (i_3 : Nat) (w_1_0 : ByteArray) (w_2_0 : Int) (w_5_0 : mxxMat1) (w_7_0 : mxxMat1) (w_3_0 : mxxMat1) (w_4_0 : Int) (w_6_0 : mxxMat3) (w_8_0 : mxxMat3) (w_9_0 : mxxMat3) (w_10_0 : mxxMat4) (w_11_0 : mxxMat4) (w_13_0 : mxxMat1) : Prop :=
  0 ≤ ((Int.ofNat i_3)) ∧
  ((Int.ofNat i_3)) < 50 ∧
  (2) ≠ 0 ∧
  MxxRuntime.hashSample (hashModel) ([114, 110, 115, 45, 98, 103, 103, 47, 114, 111, 111, 116, 45, 105, 110, 112, 117, 116, 47, 100, 105, 111, 50, 47, 108, 97, 98, 101, 108, 45, 48]) ([.bytes [109, 101, 109, 98, 101, 114], .integer w_2_0, .bytes [100, 111, 109, 97, 105, 110], .u64Le ((Int.fdiv ((Int.ofNat i_0)) (2))), .bytes [99, 111, 109, 112, 111, 110, 101, 110, 116], .u64Le (0)]) (w_1_0) w_3_0 ∧
  (25) ≠ 0 ∧
  0 ≤ 0 ∧
  0 < 1 ∧
  1 ≤ 1 ∧
  (25) ≠ 0 ∧
  (25) ≠ 0 ∧
  0 ≤ (Int.fmod ((Int.ofNat i_3)) (25)) ∧
  (Int.fmod ((Int.ofNat i_3)) (25)) < (1 + (Int.fmod ((Int.ofNat i_3)) (25))) ∧
  (1 + (Int.fmod ((Int.ofNat i_3)) (25))) ≤ 25 ∧
  MxxRuntime.sliceMatrix w_5_0 0 1 (Int.fmod ((Int.ofNat i_3)) (25)) (1 + (Int.fmod ((Int.ofNat i_3)) (25))) w_6_0 ∧
  0 ≤ 0 ∧
  0 < 1 ∧
  1 ≤ 1 ∧
  (25) ≠ 0 ∧
  (25) ≠ 0 ∧
  0 ≤ (Int.fmod ((Int.ofNat i_3)) (25)) ∧
  (Int.fmod ((Int.ofNat i_3)) (25)) < (1 + (Int.fmod ((Int.ofNat i_3)) (25))) ∧
  (1 + (Int.fmod ((Int.ofNat i_3)) (25))) ≤ 25 ∧
  MxxRuntime.sliceMatrix w_7_0 0 1 (Int.fmod ((Int.ofNat i_3)) (25)) (1 + (Int.fmod ((Int.ofNat i_3)) (25))) w_8_0 ∧
  0 ≤ w_4_0 ∧
  w_4_0 < 2 ∧
  2 = 2 ∧
  MxxRuntime.select w_4_0 [w_6_0, w_8_0] w_9_0 ∧
  MxxRuntime.gadgetDecomposeRuns backend 4096 25 w_9_0 w_10_0 ∧
  MxxRuntime.compactCenteredRebaseRuns 2048 w_10_0 w_11_0 ∧
  (2) ≠ 0 ∧
  MxxRuntime.hashSample (hashModel) ([114, 110, 115, 45, 98, 103, 103, 47, 114, 111, 111, 116, 45, 105, 110, 112, 117, 116, 47, 100, 105, 111, 50, 47, 108, 97, 98, 101, 108, 45, 48]) ([.bytes [109, 101, 109, 98, 101, 114], .integer w_2_0, .bytes [100, 111, 109, 97, 105, 110], .u64Le ((Int.fdiv ((Int.ofNat i_0)) (2))), .bytes [99, 111, 109, 112, 111, 110, 101, 110, 116], .u64Le (1)]) (w_1_0) w_13_0 ∧
  0 ≤ 0

def scope_815 (backend : MxxRuntime.BackendContext) (hashModel : MxxRuntime.HashModel) (params : Params) (i_0 : Nat) (_ : Nat) (_ : Nat) (i_3 : Nat) (inputs : ByteArray × Int × mxxMat1 × mxxMat1 × mxxMat1 × mxxMat1 × Unit) (outputs : mxxMat2 × mxxMat2 × Unit) : Prop :=
  let _params := params
  let _backend := backend
  let w_1_0 : ByteArray := inputs.1
  let w_2_0 : Int := inputs.2.1
  let w_5_0 : mxxMat1 := inputs.2.2.1
  let w_7_0 : mxxMat1 := inputs.2.2.2.1
  let w_14_0 : mxxMat1 := inputs.2.2.2.2.1
  let w_16_0 : mxxMat1 := inputs.2.2.2.2.2.1
  let w_0_0 : mxxMat2 := (MxxRuntime.unitRow ((Int.ofNat i_3)) : mxxMat2)
  ∃ (w_3_0 : mxxMat1),
    let w_4_0 : Int := (Int.fdiv ((Int.ofNat i_3)) (25))
    ∃ (w_6_0 : mxxMat3),
      ∃ (w_8_0 : mxxMat3),
        ∃ (w_9_0 : mxxMat3),
          ∃ (w_10_0 : mxxMat4),
            ∃ (w_11_0 : mxxMat4),
              let w_12_0 : mxxMat3 := MxxRuntime.matrixMul w_3_0 w_11_0
              ∃ (w_13_0 : mxxMat1),
                ∃ (w_15_0 : mxxMat3),
                  ∃ (w_17_0 : mxxMat3),
                    ∃ (w_18_0 : mxxMat3),
                      ∃ (w_19_0 : mxxMat4),
                        ∃ (w_20_0 : mxxMat4),
                          let w_21_0 : mxxMat3 := MxxRuntime.matrixMul w_13_0 w_20_0
                          let w_22_0 : mxxMat3 := MxxRuntime.matrixAdd w_12_0 w_21_0
                          ∃ (w_23_0 : mxxMat2),
                            ∃ (w_24_0 : mxxMat1),
                              let w_25_0 : mxxMat3 := MxxRuntime.matrixMul w_24_0 w_11_0
                              ∃ (w_26_0 : mxxMat1),
                                let w_27_0 : mxxMat3 := MxxRuntime.matrixMul w_26_0 w_20_0
                                let w_28_0 : mxxMat3 := MxxRuntime.matrixAdd w_25_0 w_27_0
                                ∃ (w_29_0 : mxxMat2),
                                  scope_815.constraints_0 backend hashModel i_0 i_3 w_1_0 w_2_0 w_5_0 w_7_0 w_3_0 w_4_0 w_6_0 w_8_0 w_9_0 w_10_0 w_11_0 w_13_0 ∧
    scope_815.constraints_1 backend hashModel i_0 i_3 w_1_0 w_2_0 w_14_0 w_16_0 w_0_0 w_4_0 w_15_0 w_17_0 w_18_0 w_19_0 w_20_0 w_22_0 w_23_0 w_24_0 w_26_0 w_28_0 w_29_0 outputs

abbrev scope_1537.constraints_0 (w_1_0 : Fin 50 → mxxMat2) (w_8_0 : Fin 50 → mxxMat2) (w_4_0 : Int) (w_5_0 : mxxMat2) (w_6_0 : mxxMat2) (w_9_0 : mxxMat2) (w_10_0 : mxxMat2) (outputs : mxxMat2 × mxxMat2 × Unit) : Prop :=
  0 ≤ w_4_0 ∧
  w_4_0 < 50 ∧
  MxxRuntime.familyGetDynamic w_1_0 w_4_0 w_5_0 ∧
  0 ≤ w_4_0 ∧
  w_4_0 < 50 ∧
  MxxRuntime.familyGetDynamic w_8_0 w_4_0 w_9_0 ∧
  outputs = (w_6_0, (w_10_0, ()))

def scope_1537 (backend : MxxRuntime.BackendContext) (_ : MxxRuntime.HashModel) (params : Params) (_ : Nat) (_ : Nat) (_ : Nat) (i_3 : Nat) (inputs : mxxMat2 × mxxMat2 × (Fin 50 → mxxMat2) × (Fin 50 → mxxMat2) × Unit) (outputs : mxxMat2 × mxxMat2 × Unit) : Prop :=
  let _params := params
  let _backend := backend
  let w_0_0 : mxxMat2 := inputs.1
  let w_7_0 : mxxMat2 := inputs.2.1
  let w_1_0 : Fin 50 → mxxMat2 := inputs.2.2.1
  let w_8_0 : Fin 50 → mxxMat2 := inputs.2.2.2.1
  let w_2_0 : Int := (Int.ofNat i_3)
  let w_3_0 : Int := 2
  let w_4_0 : Int := (w_2_0 + w_3_0)
  ∃ (w_5_0 : mxxMat2),
    let w_6_0 : mxxMat2 := MxxRuntime.matrixAdd w_0_0 w_5_0
    ∃ (w_9_0 : mxxMat2),
      let w_10_0 : mxxMat2 := MxxRuntime.matrixAdd w_7_0 w_9_0
      scope_1537.constraints_0 w_1_0 w_8_0 w_4_0 w_5_0 w_6_0 w_9_0 w_10_0 outputs

abbrev scope_816.constraints_2 (backend : MxxRuntime.BackendContext) (i_3 : Nat) (w_13_0 : mxxMat1) (w_15_0 : mxxMat1) (w_0_0 : mxxMat2) (w_2_0 : Int) (w_9_0 : mxxMat4) (w_10_0 : mxxMat4) (w_14_0 : mxxMat3) (w_16_0 : mxxMat3) (w_17_0 : mxxMat3) (w_18_0 : mxxMat4) (w_19_0 : mxxMat4) (w_21_0 : mxxMat3) (w_22_0 : mxxMat2) (w_27_0 : mxxMat3) (w_28_0 : mxxMat2) (outputs : mxxMat2 × mxxMat2 × Unit) : Prop :=
  MxxRuntime.compactCenteredRebaseRuns 2048 w_9_0 w_10_0 ∧
  0 ≤ 0 ∧
  0 < 1 ∧
  1 ≤ 1 ∧
  (25) ≠ 0 ∧
  (25) ≠ 0 ∧
  0 ≤ (Int.fmod ((Int.ofNat i_3)) (25)) ∧
  (Int.fmod ((Int.ofNat i_3)) (25)) < (1 + (Int.fmod ((Int.ofNat i_3)) (25))) ∧
  (1 + (Int.fmod ((Int.ofNat i_3)) (25))) ≤ 25 ∧
  MxxRuntime.sliceMatrix w_13_0 0 1 (Int.fmod ((Int.ofNat i_3)) (25)) (1 + (Int.fmod ((Int.ofNat i_3)) (25))) w_14_0 ∧
  0 ≤ 0 ∧
  0 < 1 ∧
  1 ≤ 1 ∧
  (25) ≠ 0 ∧
  (25) ≠ 0 ∧
  0 ≤ (Int.fmod ((Int.ofNat i_3)) (25)) ∧
  (Int.fmod ((Int.ofNat i_3)) (25)) < (1 + (Int.fmod ((Int.ofNat i_3)) (25))) ∧
  (1 + (Int.fmod ((Int.ofNat i_3)) (25))) ≤ 25 ∧
  MxxRuntime.sliceMatrix w_15_0 0 1 (Int.fmod ((Int.ofNat i_3)) (25)) (1 + (Int.fmod ((Int.ofNat i_3)) (25))) w_16_0 ∧
  0 ≤ w_2_0 ∧
  w_2_0 < 2 ∧
  2 = 2 ∧
  MxxRuntime.select w_2_0 [w_14_0, w_16_0] w_17_0 ∧
  MxxRuntime.gadgetDecomposeRuns backend 4096 25 w_17_0 w_18_0 ∧
  MxxRuntime.compactCenteredRebaseRuns 2048 w_18_0 w_19_0 ∧
  MxxRuntime.tensorRuns w_0_0 w_21_0 w_22_0 ∧
  MxxRuntime.tensorRuns w_0_0 w_27_0 w_28_0 ∧
  outputs = (w_22_0, (w_28_0, ()))

abbrev scope_816.constraints_1 (backend : MxxRuntime.BackendContext) (hashModel : MxxRuntime.HashModel) (i_0 : Nat) (i_1 : Nat) (i_2 : Nat) (i_3 : Nat) (w_3_0 : ByteArray) (w_2_0 : Int) (w_5_0 : mxxMat3) (w_6_0 : mxxMat1) (w_7_0 : mxxMat3) (w_8_0 : mxxMat3) (w_9_0 : mxxMat4) : Prop :=
  (1100) ≠ 0 ∧
  (5) ≠ 0 ∧
  (25) ≠ 0 ∧
  (1100) ≠ 0 ∧
  (5) ≠ 0 ∧
  (25) ≠ 0 ∧
  (8800) ≠ 0 ∧
  (1100) ≠ 0 ∧
  (1100) ≠ 0 ∧
  (5) ≠ 0 ∧
  (25) ≠ 0 ∧
  (1100) ≠ 0 ∧
  (5) ≠ 0 ∧
  (25) ≠ 0 ∧
  (8800) ≠ 0 ∧
  (2) ≠ 0 ∧
  (2) ≠ 0 ∧
  MxxRuntime.hashSample (hashModel) ([114, 110, 115, 45, 98, 103, 103, 47, 114, 104, 115, 47, 82, 104, 115, 73, 100, 40, 52, 41, 47, 49, 47, 50]) ([.bytes [112, 97, 114, 97, 109, 101, 116, 101, 114, 115], .decimal (mxxNat4), .bytes [112, 114, 111, 103, 114, 97, 109], .decimal (mxxNat6), .bytes [109, 101, 109, 98, 101, 114], .integer (((2 * (Int.fdiv (((((1 + (Int.ofNat i_2)) + (1000 * (Int.fdiv (8800) (1100)))) + ((25 * (Int.fdiv (8800) (1100))) * (Int.fdiv ((Int.fdiv ((Int.ofNat i_1)) (5))) (25)))) + ((Int.fdiv (8800) (1100)) * (Int.fmod ((Int.fdiv ((Int.ofNat i_1)) (5))) (25))))) (8800))) + (2 * (Int.fmod (((((1 + (Int.ofNat i_2)) + (1000 * (Int.fdiv (8800) (1100)))) + ((25 * (Int.fdiv (8800) (1100))) * (Int.fdiv ((Int.fdiv ((Int.ofNat i_1)) (5))) (25)))) + ((Int.fdiv (8800) (1100)) * (Int.fmod ((Int.fdiv ((Int.ofNat i_1)) (5))) (25))))) (8800))))), .bytes [100, 111, 109, 97, 105, 110], .u64Le ((Int.fdiv ((Int.ofNat i_0)) (2))), .u64Le ((Int.fmod ((Int.ofNat i_0)) (2))), .bytes [99, 111, 109, 112, 111, 110, 101, 110, 116], .u64Le (1)]) (w_3_0) w_6_0 ∧
  0 ≤ 0 ∧
  0 < 1 ∧
  1 ≤ 1 ∧
  (25) ≠ 0 ∧
  (25) ≠ 0 ∧
  0 ≤ (Int.fmod ((Int.ofNat i_3)) (25)) ∧
  (Int.fmod ((Int.ofNat i_3)) (25)) < (1 + (Int.fmod ((Int.ofNat i_3)) (25))) ∧
  (1 + (Int.fmod ((Int.ofNat i_3)) (25))) ≤ 25 ∧
  MxxRuntime.sliceMatrix w_6_0 0 1 (Int.fmod ((Int.ofNat i_3)) (25)) (1 + (Int.fmod ((Int.ofNat i_3)) (25))) w_7_0 ∧
  0 ≤ w_2_0 ∧
  w_2_0 < 2 ∧
  2 = 2 ∧
  MxxRuntime.select w_2_0 [w_5_0, w_7_0] w_8_0 ∧
  MxxRuntime.gadgetDecomposeRuns backend 4096 25 w_8_0 w_9_0

abbrev scope_816.constraints_0 (hashModel : MxxRuntime.HashModel) (i_0 : Nat) (i_1 : Nat) (i_2 : Nat) (i_3 : Nat) (w_3_0 : ByteArray) (w_4_0 : mxxMat1) (w_5_0 : mxxMat3) : Prop :=
  0 ≤ ((Int.ofNat i_3)) ∧
  ((Int.ofNat i_3)) < 50 ∧
  (25) ≠ 0 ∧
  (1100) ≠ 0 ∧
  (1100) ≠ 0 ∧
  (5) ≠ 0 ∧
  (25) ≠ 0 ∧
  (1100) ≠ 0 ∧
  (5) ≠ 0 ∧
  (25) ≠ 0 ∧
  (8800) ≠ 0 ∧
  (1100) ≠ 0 ∧
  (1100) ≠ 0 ∧
  (5) ≠ 0 ∧
  (25) ≠ 0 ∧
  (1100) ≠ 0 ∧
  (5) ≠ 0 ∧
  (25) ≠ 0 ∧
  (8800) ≠ 0 ∧
  (2) ≠ 0 ∧
  (2) ≠ 0 ∧
  MxxRuntime.hashSample (hashModel) ([114, 110, 115, 45, 98, 103, 103, 47, 114, 104, 115, 47, 82, 104, 115, 73, 100, 40, 52, 41, 47, 49, 47, 50]) ([.bytes [112, 97, 114, 97, 109, 101, 116, 101, 114, 115], .decimal (mxxNat4), .bytes [112, 114, 111, 103, 114, 97, 109], .decimal (mxxNat6), .bytes [109, 101, 109, 98, 101, 114], .integer (((2 * (Int.fdiv (((((1 + (Int.ofNat i_2)) + (1000 * (Int.fdiv (8800) (1100)))) + ((25 * (Int.fdiv (8800) (1100))) * (Int.fdiv ((Int.fdiv ((Int.ofNat i_1)) (5))) (25)))) + ((Int.fdiv (8800) (1100)) * (Int.fmod ((Int.fdiv ((Int.ofNat i_1)) (5))) (25))))) (8800))) + (2 * (Int.fmod (((((1 + (Int.ofNat i_2)) + (1000 * (Int.fdiv (8800) (1100)))) + ((25 * (Int.fdiv (8800) (1100))) * (Int.fdiv ((Int.fdiv ((Int.ofNat i_1)) (5))) (25)))) + ((Int.fdiv (8800) (1100)) * (Int.fmod ((Int.fdiv ((Int.ofNat i_1)) (5))) (25))))) (8800))))), .bytes [100, 111, 109, 97, 105, 110], .u64Le ((Int.fdiv ((Int.ofNat i_0)) (2))), .u64Le ((Int.fmod ((Int.ofNat i_0)) (2))), .bytes [99, 111, 109, 112, 111, 110, 101, 110, 116], .u64Le (0)]) (w_3_0) w_4_0 ∧
  0 ≤ 0 ∧
  0 < 1 ∧
  1 ≤ 1 ∧
  (25) ≠ 0 ∧
  (25) ≠ 0 ∧
  0 ≤ (Int.fmod ((Int.ofNat i_3)) (25)) ∧
  (Int.fmod ((Int.ofNat i_3)) (25)) < (1 + (Int.fmod ((Int.ofNat i_3)) (25))) ∧
  (1 + (Int.fmod ((Int.ofNat i_3)) (25))) ≤ 25 ∧
  MxxRuntime.sliceMatrix w_4_0 0 1 (Int.fmod ((Int.ofNat i_3)) (25)) (1 + (Int.fmod ((Int.ofNat i_3)) (25))) w_5_0 ∧
  (1100) ≠ 0

def scope_816 (backend : MxxRuntime.BackendContext) (hashModel : MxxRuntime.HashModel) (params : Params) (i_0 : Nat) (i_1 : Nat) (i_2 : Nat) (i_3 : Nat) (inputs : mxxMat1 × ByteArray × mxxMat1 × mxxMat1 × mxxMat1 × mxxMat1 × mxxMat1 × Unit) (outputs : mxxMat2 × mxxMat2 × Unit) : Prop :=
  let _params := params
  let _backend := backend
  let w_1_0 : mxxMat1 := inputs.1
  let w_3_0 : ByteArray := inputs.2.1
  let w_12_0 : mxxMat1 := inputs.2.2.1
  let w_13_0 : mxxMat1 := inputs.2.2.2.1
  let w_15_0 : mxxMat1 := inputs.2.2.2.2.1
  let w_23_0 : mxxMat1 := inputs.2.2.2.2.2.1
  let w_25_0 : mxxMat1 := inputs.2.2.2.2.2.2.1
  let w_0_0 : mxxMat2 := (MxxRuntime.unitRow ((Int.ofNat i_3)) : mxxMat2)
  let w_2_0 : Int := (Int.fdiv ((Int.ofNat i_3)) (25))
  ∃ (w_4_0 : mxxMat1),
    ∃ (w_5_0 : mxxMat3),
      ∃ (w_6_0 : mxxMat1),
        ∃ (w_7_0 : mxxMat3),
          ∃ (w_8_0 : mxxMat3),
            ∃ (w_9_0 : mxxMat4),
              ∃ (w_10_0 : mxxMat4),
                let w_11_0 : mxxMat3 := MxxRuntime.matrixMul w_1_0 w_10_0
                ∃ (w_14_0 : mxxMat3),
                  ∃ (w_16_0 : mxxMat3),
                    ∃ (w_17_0 : mxxMat3),
                      ∃ (w_18_0 : mxxMat4),
                        ∃ (w_19_0 : mxxMat4),
                          let w_20_0 : mxxMat3 := MxxRuntime.matrixMul w_12_0 w_19_0
                          let w_21_0 : mxxMat3 := MxxRuntime.matrixAdd w_11_0 w_20_0
                          ∃ (w_22_0 : mxxMat2),
                            let w_24_0 : mxxMat3 := MxxRuntime.matrixMul w_23_0 w_10_0
                            let w_26_0 : mxxMat3 := MxxRuntime.matrixMul w_25_0 w_19_0
                            let w_27_0 : mxxMat3 := MxxRuntime.matrixAdd w_24_0 w_26_0
                            ∃ (w_28_0 : mxxMat2),
                              scope_816.constraints_0 hashModel i_0 i_1 i_2 i_3 w_3_0 w_4_0 w_5_0 ∧
    scope_816.constraints_1 backend hashModel i_0 i_1 i_2 i_3 w_3_0 w_2_0 w_5_0 w_6_0 w_7_0 w_8_0 w_9_0 ∧
    scope_816.constraints_2 backend i_3 w_13_0 w_15_0 w_0_0 w_2_0 w_9_0 w_10_0 w_14_0 w_16_0 w_17_0 w_18_0 w_19_0 w_21_0 w_22_0 w_27_0 w_28_0 outputs

abbrev scope_1538.constraints_0 (w_1_0 : Fin 50 → mxxMat2) (w_8_0 : Fin 50 → mxxMat2) (w_4_0 : Int) (w_5_0 : mxxMat2) (w_6_0 : mxxMat2) (w_9_0 : mxxMat2) (w_10_0 : mxxMat2) (outputs : mxxMat2 × mxxMat2 × Unit) : Prop :=
  0 ≤ w_4_0 ∧
  w_4_0 < 50 ∧
  MxxRuntime.familyGetDynamic w_1_0 w_4_0 w_5_0 ∧
  0 ≤ w_4_0 ∧
  w_4_0 < 50 ∧
  MxxRuntime.familyGetDynamic w_8_0 w_4_0 w_9_0 ∧
  outputs = (w_6_0, (w_10_0, ()))

def scope_1538 (backend : MxxRuntime.BackendContext) (_ : MxxRuntime.HashModel) (params : Params) (_ : Nat) (_ : Nat) (_ : Nat) (i_3 : Nat) (inputs : mxxMat2 × mxxMat2 × (Fin 50 → mxxMat2) × (Fin 50 → mxxMat2) × Unit) (outputs : mxxMat2 × mxxMat2 × Unit) : Prop :=
  let _params := params
  let _backend := backend
  let w_0_0 : mxxMat2 := inputs.1
  let w_7_0 : mxxMat2 := inputs.2.1
  let w_1_0 : Fin 50 → mxxMat2 := inputs.2.2.1
  let w_8_0 : Fin 50 → mxxMat2 := inputs.2.2.2.1
  let w_2_0 : Int := (Int.ofNat i_3)
  let w_3_0 : Int := 2
  let w_4_0 : Int := (w_2_0 + w_3_0)
  ∃ (w_5_0 : mxxMat2),
    let w_6_0 : mxxMat2 := MxxRuntime.matrixAdd w_0_0 w_5_0
    ∃ (w_9_0 : mxxMat2),
      let w_10_0 : mxxMat2 := MxxRuntime.matrixAdd w_7_0 w_9_0
      scope_1538.constraints_0 w_1_0 w_8_0 w_4_0 w_5_0 w_6_0 w_9_0 w_10_0 outputs

abbrev scope_927.constraints_1 (backend : MxxRuntime.BackendContext) (hashModel : MxxRuntime.HashModel) (i_0 : Nat) (i_4 : Nat) (w_1_0 : ByteArray) (w_2_0 : Int) (w_14_0 : mxxMat1) (w_16_0 : mxxMat1) (w_0_0 : mxxMat2) (w_4_0 : Int) (w_15_0 : mxxMat3) (w_17_0 : mxxMat3) (w_18_0 : mxxMat3) (w_19_0 : mxxMat4) (w_20_0 : mxxMat4) (w_22_0 : mxxMat3) (w_23_0 : mxxMat2) (w_24_0 : mxxMat1) (w_26_0 : mxxMat1) (w_28_0 : mxxMat3) (w_29_0 : mxxMat2) (outputs : mxxMat2 × mxxMat2 × Unit) : Prop :=
  0 < 1 ∧
  1 ≤ 1 ∧
  (25) ≠ 0 ∧
  (25) ≠ 0 ∧
  0 ≤ (Int.fmod ((Int.ofNat i_4)) (25)) ∧
  (Int.fmod ((Int.ofNat i_4)) (25)) < (1 + (Int.fmod ((Int.ofNat i_4)) (25))) ∧
  (1 + (Int.fmod ((Int.ofNat i_4)) (25))) ≤ 25 ∧
  MxxRuntime.sliceMatrix w_14_0 0 1 (Int.fmod ((Int.ofNat i_4)) (25)) (1 + (Int.fmod ((Int.ofNat i_4)) (25))) w_15_0 ∧
  0 ≤ 0 ∧
  0 < 1 ∧
  1 ≤ 1 ∧
  (25) ≠ 0 ∧
  (25) ≠ 0 ∧
  0 ≤ (Int.fmod ((Int.ofNat i_4)) (25)) ∧
  (Int.fmod ((Int.ofNat i_4)) (25)) < (1 + (Int.fmod ((Int.ofNat i_4)) (25))) ∧
  (1 + (Int.fmod ((Int.ofNat i_4)) (25))) ≤ 25 ∧
  MxxRuntime.sliceMatrix w_16_0 0 1 (Int.fmod ((Int.ofNat i_4)) (25)) (1 + (Int.fmod ((Int.ofNat i_4)) (25))) w_17_0 ∧
  0 ≤ w_4_0 ∧
  w_4_0 < 2 ∧
  2 = 2 ∧
  MxxRuntime.select w_4_0 [w_15_0, w_17_0] w_18_0 ∧
  MxxRuntime.gadgetDecomposeRuns backend 4096 25 w_18_0 w_19_0 ∧
  MxxRuntime.compactCenteredRebaseRuns 2048 w_19_0 w_20_0 ∧
  MxxRuntime.tensorRuns w_0_0 w_22_0 w_23_0 ∧
  (2) ≠ 0 ∧
  MxxRuntime.hashSample (hashModel) ([114, 110, 115, 45, 98, 103, 103, 47, 114, 111, 111, 116, 45, 105, 110, 112, 117, 116, 47, 100, 105, 111, 50, 47, 108, 97, 98, 101, 108, 45, 48]) ([.bytes [109, 101, 109, 98, 101, 114], .integer w_2_0, .bytes [100, 111, 109, 97, 105, 110], .u64Le ((Int.fdiv ((Int.ofNat i_0)) (2))), .bytes [99, 111, 109, 112, 111, 110, 101, 110, 116], .u64Le (2)]) (w_1_0) w_24_0 ∧
  (2) ≠ 0 ∧
  MxxRuntime.hashSample (hashModel) ([114, 110, 115, 45, 98, 103, 103, 47, 114, 111, 111, 116, 45, 105, 110, 112, 117, 116, 47, 100, 105, 111, 50, 47, 108, 97, 98, 101, 108, 45, 48]) ([.bytes [109, 101, 109, 98, 101, 114], .integer w_2_0, .bytes [100, 111, 109, 97, 105, 110], .u64Le ((Int.fdiv ((Int.ofNat i_0)) (2))), .bytes [99, 111, 109, 112, 111, 110, 101, 110, 116], .u64Le (3)]) (w_1_0) w_26_0 ∧
  MxxRuntime.tensorRuns w_0_0 w_28_0 w_29_0 ∧
  outputs = (w_23_0, (w_29_0, ()))

abbrev scope_927.constraints_0 (backend : MxxRuntime.BackendContext) (hashModel : MxxRuntime.HashModel) (i_0 : Nat) (i_4 : Nat) (w_1_0 : ByteArray) (w_2_0 : Int) (w_5_0 : mxxMat1) (w_7_0 : mxxMat1) (w_3_0 : mxxMat1) (w_4_0 : Int) (w_6_0 : mxxMat3) (w_8_0 : mxxMat3) (w_9_0 : mxxMat3) (w_10_0 : mxxMat4) (w_11_0 : mxxMat4) (w_13_0 : mxxMat1) : Prop :=
  0 ≤ ((Int.ofNat i_4)) ∧
  ((Int.ofNat i_4)) < 50 ∧
  (2) ≠ 0 ∧
  MxxRuntime.hashSample (hashModel) ([114, 110, 115, 45, 98, 103, 103, 47, 114, 111, 111, 116, 45, 105, 110, 112, 117, 116, 47, 100, 105, 111, 50, 47, 108, 97, 98, 101, 108, 45, 48]) ([.bytes [109, 101, 109, 98, 101, 114], .integer w_2_0, .bytes [100, 111, 109, 97, 105, 110], .u64Le ((Int.fdiv ((Int.ofNat i_0)) (2))), .bytes [99, 111, 109, 112, 111, 110, 101, 110, 116], .u64Le (0)]) (w_1_0) w_3_0 ∧
  (25) ≠ 0 ∧
  0 ≤ 0 ∧
  0 < 1 ∧
  1 ≤ 1 ∧
  (25) ≠ 0 ∧
  (25) ≠ 0 ∧
  0 ≤ (Int.fmod ((Int.ofNat i_4)) (25)) ∧
  (Int.fmod ((Int.ofNat i_4)) (25)) < (1 + (Int.fmod ((Int.ofNat i_4)) (25))) ∧
  (1 + (Int.fmod ((Int.ofNat i_4)) (25))) ≤ 25 ∧
  MxxRuntime.sliceMatrix w_5_0 0 1 (Int.fmod ((Int.ofNat i_4)) (25)) (1 + (Int.fmod ((Int.ofNat i_4)) (25))) w_6_0 ∧
  0 ≤ 0 ∧
  0 < 1 ∧
  1 ≤ 1 ∧
  (25) ≠ 0 ∧
  (25) ≠ 0 ∧
  0 ≤ (Int.fmod ((Int.ofNat i_4)) (25)) ∧
  (Int.fmod ((Int.ofNat i_4)) (25)) < (1 + (Int.fmod ((Int.ofNat i_4)) (25))) ∧
  (1 + (Int.fmod ((Int.ofNat i_4)) (25))) ≤ 25 ∧
  MxxRuntime.sliceMatrix w_7_0 0 1 (Int.fmod ((Int.ofNat i_4)) (25)) (1 + (Int.fmod ((Int.ofNat i_4)) (25))) w_8_0 ∧
  0 ≤ w_4_0 ∧
  w_4_0 < 2 ∧
  2 = 2 ∧
  MxxRuntime.select w_4_0 [w_6_0, w_8_0] w_9_0 ∧
  MxxRuntime.gadgetDecomposeRuns backend 4096 25 w_9_0 w_10_0 ∧
  MxxRuntime.compactCenteredRebaseRuns 2048 w_10_0 w_11_0 ∧
  (2) ≠ 0 ∧
  MxxRuntime.hashSample (hashModel) ([114, 110, 115, 45, 98, 103, 103, 47, 114, 111, 111, 116, 45, 105, 110, 112, 117, 116, 47, 100, 105, 111, 50, 47, 108, 97, 98, 101, 108, 45, 48]) ([.bytes [109, 101, 109, 98, 101, 114], .integer w_2_0, .bytes [100, 111, 109, 97, 105, 110], .u64Le ((Int.fdiv ((Int.ofNat i_0)) (2))), .bytes [99, 111, 109, 112, 111, 110, 101, 110, 116], .u64Le (1)]) (w_1_0) w_13_0 ∧
  0 ≤ 0

def scope_927 (backend : MxxRuntime.BackendContext) (hashModel : MxxRuntime.HashModel) (params : Params) (i_0 : Nat) (_ : Nat) (_ : Nat) (_ : Nat) (i_4 : Nat) (inputs : ByteArray × Int × mxxMat1 × mxxMat1 × mxxMat1 × mxxMat1 × Unit) (outputs : mxxMat2 × mxxMat2 × Unit) : Prop :=
  let _params := params
  let _backend := backend
  let w_1_0 : ByteArray := inputs.1
  let w_2_0 : Int := inputs.2.1
  let w_5_0 : mxxMat1 := inputs.2.2.1
  let w_7_0 : mxxMat1 := inputs.2.2.2.1
  let w_14_0 : mxxMat1 := inputs.2.2.2.2.1
  let w_16_0 : mxxMat1 := inputs.2.2.2.2.2.1
  let w_0_0 : mxxMat2 := (MxxRuntime.unitRow ((Int.ofNat i_4)) : mxxMat2)
  ∃ (w_3_0 : mxxMat1),
    let w_4_0 : Int := (Int.fdiv ((Int.ofNat i_4)) (25))
    ∃ (w_6_0 : mxxMat3),
      ∃ (w_8_0 : mxxMat3),
        ∃ (w_9_0 : mxxMat3),
          ∃ (w_10_0 : mxxMat4),
            ∃ (w_11_0 : mxxMat4),
              let w_12_0 : mxxMat3 := MxxRuntime.matrixMul w_3_0 w_11_0
              ∃ (w_13_0 : mxxMat1),
                ∃ (w_15_0 : mxxMat3),
                  ∃ (w_17_0 : mxxMat3),
                    ∃ (w_18_0 : mxxMat3),
                      ∃ (w_19_0 : mxxMat4),
                        ∃ (w_20_0 : mxxMat4),
                          let w_21_0 : mxxMat3 := MxxRuntime.matrixMul w_13_0 w_20_0
                          let w_22_0 : mxxMat3 := MxxRuntime.matrixAdd w_12_0 w_21_0
                          ∃ (w_23_0 : mxxMat2),
                            ∃ (w_24_0 : mxxMat1),
                              let w_25_0 : mxxMat3 := MxxRuntime.matrixMul w_24_0 w_11_0
                              ∃ (w_26_0 : mxxMat1),
                                let w_27_0 : mxxMat3 := MxxRuntime.matrixMul w_26_0 w_20_0
                                let w_28_0 : mxxMat3 := MxxRuntime.matrixAdd w_25_0 w_27_0
                                ∃ (w_29_0 : mxxMat2),
                                  scope_927.constraints_0 backend hashModel i_0 i_4 w_1_0 w_2_0 w_5_0 w_7_0 w_3_0 w_4_0 w_6_0 w_8_0 w_9_0 w_10_0 w_11_0 w_13_0 ∧
    scope_927.constraints_1 backend hashModel i_0 i_4 w_1_0 w_2_0 w_14_0 w_16_0 w_0_0 w_4_0 w_15_0 w_17_0 w_18_0 w_19_0 w_20_0 w_22_0 w_23_0 w_24_0 w_26_0 w_28_0 w_29_0 outputs

abbrev scope_1655.constraints_0 (w_1_0 : Fin 50 → mxxMat2) (w_8_0 : Fin 50 → mxxMat2) (w_4_0 : Int) (w_5_0 : mxxMat2) (w_6_0 : mxxMat2) (w_9_0 : mxxMat2) (w_10_0 : mxxMat2) (outputs : mxxMat2 × mxxMat2 × Unit) : Prop :=
  0 ≤ w_4_0 ∧
  w_4_0 < 50 ∧
  MxxRuntime.familyGetDynamic w_1_0 w_4_0 w_5_0 ∧
  0 ≤ w_4_0 ∧
  w_4_0 < 50 ∧
  MxxRuntime.familyGetDynamic w_8_0 w_4_0 w_9_0 ∧
  outputs = (w_6_0, (w_10_0, ()))

def scope_1655 (backend : MxxRuntime.BackendContext) (_ : MxxRuntime.HashModel) (params : Params) (_ : Nat) (_ : Nat) (_ : Nat) (_ : Nat) (i_4 : Nat) (inputs : mxxMat2 × mxxMat2 × (Fin 50 → mxxMat2) × (Fin 50 → mxxMat2) × Unit) (outputs : mxxMat2 × mxxMat2 × Unit) : Prop :=
  let _params := params
  let _backend := backend
  let w_0_0 : mxxMat2 := inputs.1
  let w_7_0 : mxxMat2 := inputs.2.1
  let w_1_0 : Fin 50 → mxxMat2 := inputs.2.2.1
  let w_8_0 : Fin 50 → mxxMat2 := inputs.2.2.2.1
  let w_2_0 : Int := (Int.ofNat i_4)
  let w_3_0 : Int := 2
  let w_4_0 : Int := (w_2_0 + w_3_0)
  ∃ (w_5_0 : mxxMat2),
    let w_6_0 : mxxMat2 := MxxRuntime.matrixAdd w_0_0 w_5_0
    ∃ (w_9_0 : mxxMat2),
      let w_10_0 : mxxMat2 := MxxRuntime.matrixAdd w_7_0 w_9_0
      scope_1655.constraints_0 w_1_0 w_8_0 w_4_0 w_5_0 w_6_0 w_9_0 w_10_0 outputs

abbrev scope_928.constraints_2 (backend : MxxRuntime.BackendContext) (i_4 : Nat) (w_13_0 : mxxMat1) (w_15_0 : mxxMat1) (w_0_0 : mxxMat2) (w_2_0 : Int) (w_9_0 : mxxMat4) (w_10_0 : mxxMat4) (w_14_0 : mxxMat3) (w_16_0 : mxxMat3) (w_17_0 : mxxMat3) (w_18_0 : mxxMat4) (w_19_0 : mxxMat4) (w_21_0 : mxxMat3) (w_22_0 : mxxMat2) (w_27_0 : mxxMat3) (w_28_0 : mxxMat2) (outputs : mxxMat2 × mxxMat2 × Unit) : Prop :=
  MxxRuntime.compactCenteredRebaseRuns 2048 w_9_0 w_10_0 ∧
  0 ≤ 0 ∧
  0 < 1 ∧
  1 ≤ 1 ∧
  (25) ≠ 0 ∧
  (25) ≠ 0 ∧
  0 ≤ (Int.fmod ((Int.ofNat i_4)) (25)) ∧
  (Int.fmod ((Int.ofNat i_4)) (25)) < (1 + (Int.fmod ((Int.ofNat i_4)) (25))) ∧
  (1 + (Int.fmod ((Int.ofNat i_4)) (25))) ≤ 25 ∧
  MxxRuntime.sliceMatrix w_13_0 0 1 (Int.fmod ((Int.ofNat i_4)) (25)) (1 + (Int.fmod ((Int.ofNat i_4)) (25))) w_14_0 ∧
  0 ≤ 0 ∧
  0 < 1 ∧
  1 ≤ 1 ∧
  (25) ≠ 0 ∧
  (25) ≠ 0 ∧
  0 ≤ (Int.fmod ((Int.ofNat i_4)) (25)) ∧
  (Int.fmod ((Int.ofNat i_4)) (25)) < (1 + (Int.fmod ((Int.ofNat i_4)) (25))) ∧
  (1 + (Int.fmod ((Int.ofNat i_4)) (25))) ≤ 25 ∧
  MxxRuntime.sliceMatrix w_15_0 0 1 (Int.fmod ((Int.ofNat i_4)) (25)) (1 + (Int.fmod ((Int.ofNat i_4)) (25))) w_16_0 ∧
  0 ≤ w_2_0 ∧
  w_2_0 < 2 ∧
  2 = 2 ∧
  MxxRuntime.select w_2_0 [w_14_0, w_16_0] w_17_0 ∧
  MxxRuntime.gadgetDecomposeRuns backend 4096 25 w_17_0 w_18_0 ∧
  MxxRuntime.compactCenteredRebaseRuns 2048 w_18_0 w_19_0 ∧
  MxxRuntime.tensorRuns w_0_0 w_21_0 w_22_0 ∧
  MxxRuntime.tensorRuns w_0_0 w_27_0 w_28_0 ∧
  outputs = (w_22_0, (w_28_0, ()))

abbrev scope_928.constraints_1 (backend : MxxRuntime.BackendContext) (hashModel : MxxRuntime.HashModel) (i_0 : Nat) (i_1 : Nat) (i_2 : Nat) (i_3 : Nat) (i_4 : Nat) (w_3_0 : ByteArray) (w_2_0 : Int) (w_5_0 : mxxMat3) (w_6_0 : mxxMat1) (w_7_0 : mxxMat3) (w_8_0 : mxxMat3) (w_9_0 : mxxMat4) : Prop :=
  (1100) ≠ 0 ∧
  (5) ≠ 0 ∧
  (25) ≠ 0 ∧
  (1100) ≠ 0 ∧
  (5) ≠ 0 ∧
  (25) ≠ 0 ∧
  (8800) ≠ 0 ∧
  (1100) ≠ 0 ∧
  (1100) ≠ 0 ∧
  (5) ≠ 0 ∧
  (25) ≠ 0 ∧
  (1100) ≠ 0 ∧
  (5) ≠ 0 ∧
  (25) ≠ 0 ∧
  (8800) ≠ 0 ∧
  (2) ≠ 0 ∧
  (2) ≠ 0 ∧
  MxxRuntime.hashSample (hashModel) ([114, 110, 115, 45, 98, 103, 103, 47, 114, 104, 115, 47, 82, 104, 115, 73, 100, 40, 52, 41, 47, 49, 47, 50]) ([.bytes [112, 97, 114, 97, 109, 101, 116, 101, 114, 115], .decimal (mxxNat4), .bytes [112, 114, 111, 103, 114, 97, 109], .decimal (mxxNat6), .bytes [109, 101, 109, 98, 101, 114], .integer ((((1 + (Int.ofNat i_3)) + (2 * (Int.fdiv (((((1 + (Int.ofNat i_2)) + (1000 * (Int.fdiv (8800) (1100)))) + ((25 * (Int.fdiv (8800) (1100))) * (Int.fdiv ((Int.fdiv ((Int.ofNat i_1)) (5))) (25)))) + ((Int.fdiv (8800) (1100)) * (Int.fmod ((Int.fdiv ((Int.ofNat i_1)) (5))) (25))))) (8800)))) + (2 * (Int.fmod (((((1 + (Int.ofNat i_2)) + (1000 * (Int.fdiv (8800) (1100)))) + ((25 * (Int.fdiv (8800) (1100))) * (Int.fdiv ((Int.fdiv ((Int.ofNat i_1)) (5))) (25)))) + ((Int.fdiv (8800) (1100)) * (Int.fmod ((Int.fdiv ((Int.ofNat i_1)) (5))) (25))))) (8800))))), .bytes [100, 111, 109, 97, 105, 110], .u64Le ((Int.fdiv ((Int.ofNat i_0)) (2))), .u64Le ((Int.fmod ((Int.ofNat i_0)) (2))), .bytes [99, 111, 109, 112, 111, 110, 101, 110, 116], .u64Le (1)]) (w_3_0) w_6_0 ∧
  0 ≤ 0 ∧
  0 < 1 ∧
  1 ≤ 1 ∧
  (25) ≠ 0 ∧
  (25) ≠ 0 ∧
  0 ≤ (Int.fmod ((Int.ofNat i_4)) (25)) ∧
  (Int.fmod ((Int.ofNat i_4)) (25)) < (1 + (Int.fmod ((Int.ofNat i_4)) (25))) ∧
  (1 + (Int.fmod ((Int.ofNat i_4)) (25))) ≤ 25 ∧
  MxxRuntime.sliceMatrix w_6_0 0 1 (Int.fmod ((Int.ofNat i_4)) (25)) (1 + (Int.fmod ((Int.ofNat i_4)) (25))) w_7_0 ∧
  0 ≤ w_2_0 ∧
  w_2_0 < 2 ∧
  2 = 2 ∧
  MxxRuntime.select w_2_0 [w_5_0, w_7_0] w_8_0 ∧
  MxxRuntime.gadgetDecomposeRuns backend 4096 25 w_8_0 w_9_0

abbrev scope_928.constraints_0 (hashModel : MxxRuntime.HashModel) (i_0 : Nat) (i_1 : Nat) (i_2 : Nat) (i_3 : Nat) (i_4 : Nat) (w_3_0 : ByteArray) (w_4_0 : mxxMat1) (w_5_0 : mxxMat3) : Prop :=
  0 ≤ ((Int.ofNat i_4)) ∧
  ((Int.ofNat i_4)) < 50 ∧
  (25) ≠ 0 ∧
  (1100) ≠ 0 ∧
  (1100) ≠ 0 ∧
  (5) ≠ 0 ∧
  (25) ≠ 0 ∧
  (1100) ≠ 0 ∧
  (5) ≠ 0 ∧
  (25) ≠ 0 ∧
  (8800) ≠ 0 ∧
  (1100) ≠ 0 ∧
  (1100) ≠ 0 ∧
  (5) ≠ 0 ∧
  (25) ≠ 0 ∧
  (1100) ≠ 0 ∧
  (5) ≠ 0 ∧
  (25) ≠ 0 ∧
  (8800) ≠ 0 ∧
  (2) ≠ 0 ∧
  (2) ≠ 0 ∧
  MxxRuntime.hashSample (hashModel) ([114, 110, 115, 45, 98, 103, 103, 47, 114, 104, 115, 47, 82, 104, 115, 73, 100, 40, 52, 41, 47, 49, 47, 50]) ([.bytes [112, 97, 114, 97, 109, 101, 116, 101, 114, 115], .decimal (mxxNat4), .bytes [112, 114, 111, 103, 114, 97, 109], .decimal (mxxNat6), .bytes [109, 101, 109, 98, 101, 114], .integer ((((1 + (Int.ofNat i_3)) + (2 * (Int.fdiv (((((1 + (Int.ofNat i_2)) + (1000 * (Int.fdiv (8800) (1100)))) + ((25 * (Int.fdiv (8800) (1100))) * (Int.fdiv ((Int.fdiv ((Int.ofNat i_1)) (5))) (25)))) + ((Int.fdiv (8800) (1100)) * (Int.fmod ((Int.fdiv ((Int.ofNat i_1)) (5))) (25))))) (8800)))) + (2 * (Int.fmod (((((1 + (Int.ofNat i_2)) + (1000 * (Int.fdiv (8800) (1100)))) + ((25 * (Int.fdiv (8800) (1100))) * (Int.fdiv ((Int.fdiv ((Int.ofNat i_1)) (5))) (25)))) + ((Int.fdiv (8800) (1100)) * (Int.fmod ((Int.fdiv ((Int.ofNat i_1)) (5))) (25))))) (8800))))), .bytes [100, 111, 109, 97, 105, 110], .u64Le ((Int.fdiv ((Int.ofNat i_0)) (2))), .u64Le ((Int.fmod ((Int.ofNat i_0)) (2))), .bytes [99, 111, 109, 112, 111, 110, 101, 110, 116], .u64Le (0)]) (w_3_0) w_4_0 ∧
  0 ≤ 0 ∧
  0 < 1 ∧
  1 ≤ 1 ∧
  (25) ≠ 0 ∧
  (25) ≠ 0 ∧
  0 ≤ (Int.fmod ((Int.ofNat i_4)) (25)) ∧
  (Int.fmod ((Int.ofNat i_4)) (25)) < (1 + (Int.fmod ((Int.ofNat i_4)) (25))) ∧
  (1 + (Int.fmod ((Int.ofNat i_4)) (25))) ≤ 25 ∧
  MxxRuntime.sliceMatrix w_4_0 0 1 (Int.fmod ((Int.ofNat i_4)) (25)) (1 + (Int.fmod ((Int.ofNat i_4)) (25))) w_5_0 ∧
  (1100) ≠ 0

def scope_928 (backend : MxxRuntime.BackendContext) (hashModel : MxxRuntime.HashModel) (params : Params) (i_0 : Nat) (i_1 : Nat) (i_2 : Nat) (i_3 : Nat) (i_4 : Nat) (inputs : mxxMat1 × ByteArray × mxxMat1 × mxxMat1 × mxxMat1 × mxxMat1 × mxxMat1 × Unit) (outputs : mxxMat2 × mxxMat2 × Unit) : Prop :=
  let _params := params
  let _backend := backend
  let w_1_0 : mxxMat1 := inputs.1
  let w_3_0 : ByteArray := inputs.2.1
  let w_12_0 : mxxMat1 := inputs.2.2.1
  let w_13_0 : mxxMat1 := inputs.2.2.2.1
  let w_15_0 : mxxMat1 := inputs.2.2.2.2.1
  let w_23_0 : mxxMat1 := inputs.2.2.2.2.2.1
  let w_25_0 : mxxMat1 := inputs.2.2.2.2.2.2.1
  let w_0_0 : mxxMat2 := (MxxRuntime.unitRow ((Int.ofNat i_4)) : mxxMat2)
  let w_2_0 : Int := (Int.fdiv ((Int.ofNat i_4)) (25))
  ∃ (w_4_0 : mxxMat1),
    ∃ (w_5_0 : mxxMat3),
      ∃ (w_6_0 : mxxMat1),
        ∃ (w_7_0 : mxxMat3),
          ∃ (w_8_0 : mxxMat3),
            ∃ (w_9_0 : mxxMat4),
              ∃ (w_10_0 : mxxMat4),
                let w_11_0 : mxxMat3 := MxxRuntime.matrixMul w_1_0 w_10_0
                ∃ (w_14_0 : mxxMat3),
                  ∃ (w_16_0 : mxxMat3),
                    ∃ (w_17_0 : mxxMat3),
                      ∃ (w_18_0 : mxxMat4),
                        ∃ (w_19_0 : mxxMat4),
                          let w_20_0 : mxxMat3 := MxxRuntime.matrixMul w_12_0 w_19_0
                          let w_21_0 : mxxMat3 := MxxRuntime.matrixAdd w_11_0 w_20_0
                          ∃ (w_22_0 : mxxMat2),
                            let w_24_0 : mxxMat3 := MxxRuntime.matrixMul w_23_0 w_10_0
                            let w_26_0 : mxxMat3 := MxxRuntime.matrixMul w_25_0 w_19_0
                            let w_27_0 : mxxMat3 := MxxRuntime.matrixAdd w_24_0 w_26_0
                            ∃ (w_28_0 : mxxMat2),
                              scope_928.constraints_0 hashModel i_0 i_1 i_2 i_3 i_4 w_3_0 w_4_0 w_5_0 ∧
    scope_928.constraints_1 backend hashModel i_0 i_1 i_2 i_3 i_4 w_3_0 w_2_0 w_5_0 w_6_0 w_7_0 w_8_0 w_9_0 ∧
    scope_928.constraints_2 backend i_4 w_13_0 w_15_0 w_0_0 w_2_0 w_9_0 w_10_0 w_14_0 w_16_0 w_17_0 w_18_0 w_19_0 w_21_0 w_22_0 w_27_0 w_28_0 outputs

abbrev scope_1656.constraints_0 (w_1_0 : Fin 50 → mxxMat2) (w_8_0 : Fin 50 → mxxMat2) (w_4_0 : Int) (w_5_0 : mxxMat2) (w_6_0 : mxxMat2) (w_9_0 : mxxMat2) (w_10_0 : mxxMat2) (outputs : mxxMat2 × mxxMat2 × Unit) : Prop :=
  0 ≤ w_4_0 ∧
  w_4_0 < 50 ∧
  MxxRuntime.familyGetDynamic w_1_0 w_4_0 w_5_0 ∧
  0 ≤ w_4_0 ∧
  w_4_0 < 50 ∧
  MxxRuntime.familyGetDynamic w_8_0 w_4_0 w_9_0 ∧
  outputs = (w_6_0, (w_10_0, ()))

def scope_1656 (backend : MxxRuntime.BackendContext) (_ : MxxRuntime.HashModel) (params : Params) (_ : Nat) (_ : Nat) (_ : Nat) (_ : Nat) (i_4 : Nat) (inputs : mxxMat2 × mxxMat2 × (Fin 50 → mxxMat2) × (Fin 50 → mxxMat2) × Unit) (outputs : mxxMat2 × mxxMat2 × Unit) : Prop :=
  let _params := params
  let _backend := backend
  let w_0_0 : mxxMat2 := inputs.1
  let w_7_0 : mxxMat2 := inputs.2.1
  let w_1_0 : Fin 50 → mxxMat2 := inputs.2.2.1
  let w_8_0 : Fin 50 → mxxMat2 := inputs.2.2.2.1
  let w_2_0 : Int := (Int.ofNat i_4)
  let w_3_0 : Int := 2
  let w_4_0 : Int := (w_2_0 + w_3_0)
  ∃ (w_5_0 : mxxMat2),
    let w_6_0 : mxxMat2 := MxxRuntime.matrixAdd w_0_0 w_5_0
    ∃ (w_9_0 : mxxMat2),
      let w_10_0 : mxxMat2 := MxxRuntime.matrixAdd w_7_0 w_9_0
      scope_1656.constraints_0 w_1_0 w_8_0 w_4_0 w_5_0 w_6_0 w_9_0 w_10_0 outputs

abbrev scope_1539.InputType : Type :=
  mxxMat1 × mxxMat1 × mxxMat1 × mxxMat1 × ByteArray × (Fin 35200 → Int) × Int × mxxMat1 × mxxMat1 × mxxMat1 × mxxMat1 × ByteArray × (Fin 17600 → mxxMat1) × (Fin 17600 → mxxMat1) × Unit

set_option genInjectivity false in
set_option genSizeOf false in
structure scope_1539.Witness where
  w_6_0 : Int
  w_11_0 : Fin 50 → mxxMat2
  w_11_1 : Fin 50 → mxxMat2
  w_12_0 : mxxMat2
  w_13_0 : mxxMat2
  w_15_0 : mxxMat2
  w_16_0 : mxxMat2
  w_18_0 : mxxMat2
  w_18_1 : mxxMat2
  w_19_0 : mxxMat1
  w_21_0 : mxxMat1
  w_24_0 : mxxMat1
  w_26_0 : mxxMat1
  w_27_0 : mxxMat1
  w_28_0 : mxxMat1
  w_29_0 : Fin 50 → mxxMat2
  w_29_1 : Fin 50 → mxxMat2
  w_30_0 : mxxMat2
  w_31_0 : mxxMat2
  w_33_0 : mxxMat2
  w_34_0 : mxxMat2
  w_36_0 : mxxMat2
  w_36_1 : mxxMat2
  w_37_0 : mxxMat1
  w_40_0 : mxxMat1
  w_43_0 : mxxMat1
  w_46_0 : mxxMat1

abbrev scope_1539.constraints_3 (w_36_0 : mxxMat2) (w_36_1 : mxxMat2) (w_38_0 : mxxMat1) (w_40_0 : mxxMat1) (w_41_0 : mxxMat1) (w_43_0 : mxxMat1) (w_44_0 : mxxMat1) (w_46_0 : mxxMat1) (w_47_0 : mxxMat1) (outputs : mxxMat1 × mxxMat1 × mxxMat1 × mxxMat1 × Unit) : Prop :=
  25 < 50 ∧
  50 ≤ 50 ∧
  MxxRuntime.sliceMatrix w_36_0 0 1 25 50 w_40_0 ∧
  0 ≤ 0 ∧
  0 < 1 ∧
  1 ≤ 1 ∧
  0 ≤ 0 ∧
  0 < 25 ∧
  25 ≤ 50 ∧
  MxxRuntime.sliceMatrix w_36_1 0 1 0 25 w_43_0 ∧
  0 ≤ 0 ∧
  0 < 1 ∧
  1 ≤ 1 ∧
  0 ≤ 25 ∧
  25 < 50 ∧
  50 ≤ 50 ∧
  MxxRuntime.sliceMatrix w_36_1 0 1 25 50 w_46_0 ∧
  outputs = (w_38_0, (w_41_0, (w_44_0, (w_47_0, ()))))

abbrev scope_1539.constraints_2 (backend : MxxRuntime.BackendContext) (hashModel : MxxRuntime.HashModel) (params : Params) (i_0 : Nat) (i_1 : Nat) (i_2 : Nat) (i_3 : Nat) (w_20_0 : ByteArray) (w_18_1 : mxxMat2) (w_19_0 : mxxMat1) (w_21_0 : mxxMat1) (w_24_0 : mxxMat1) (w_26_0 : mxxMat1) (w_27_0 : mxxMat1) (w_28_0 : mxxMat1) (w_29_0 : Fin 50 → mxxMat2) (w_29_1 : Fin 50 → mxxMat2) (w_30_0 : mxxMat2) (w_31_0 : mxxMat2) (w_32_0 : mxxMat2) (w_33_0 : mxxMat2) (w_34_0 : mxxMat2) (w_35_0 : mxxMat2) (w_36_0 : mxxMat2) (w_36_1 : mxxMat2) (w_37_0 : mxxMat1) : Prop :=
  0 < 1 ∧
  1 ≤ 1 ∧
  0 ≤ 0 ∧
  0 < 25 ∧
  25 ≤ 50 ∧
  MxxRuntime.sliceMatrix w_18_1 0 1 0 25 w_27_0 ∧
  0 ≤ 0 ∧
  0 < 1 ∧
  1 ≤ 1 ∧
  0 ≤ 25 ∧
  25 < 50 ∧
  50 ≤ 50 ∧
  MxxRuntime.sliceMatrix w_18_1 0 1 25 50 w_28_0 ∧
  (50) = 50 ∧
  (∀ i : Fin 50, scope_928 backend hashModel params i_0 i_1 i_2 i_3 i (w_19_0, (w_20_0, (w_21_0, (w_24_0, (w_26_0, (w_27_0, (w_28_0, ()))))))) ((w_29_0 i), ((w_29_1 i), ()))) ∧
  MxxRuntime.familyGetStatic w_29_0 (0) w_30_0 ∧
  MxxRuntime.familyGetStatic w_29_0 (1) w_31_0 ∧
  MxxRuntime.familyGetStatic w_29_1 (0) w_33_0 ∧
  MxxRuntime.familyGetStatic w_29_1 (1) w_34_0 ∧
  0 ≤ (48) ∧
  MxxIR.IterRuns (fun (i : Nat) (current next : mxxMat2 × mxxMat2 × Unit) => scope_1656 backend hashModel params i_0 i_1 i_2 i_3 i (current.1, (current.2.1, (w_29_0, (w_29_1, ())))) next) (Int.toNat (48)) (w_32_0, (w_35_0, ())) (w_36_0, (w_36_1, ())) ∧
  0 ≤ 0 ∧
  0 < 1 ∧
  1 ≤ 1 ∧
  0 ≤ 0 ∧
  0 < 25 ∧
  25 ≤ 50 ∧
  MxxRuntime.sliceMatrix w_36_0 0 1 0 25 w_37_0 ∧
  0 ≤ 0 ∧
  0 < 1 ∧
  1 ≤ 1 ∧
  0 ≤ 25

abbrev scope_1539.constraints_1 (w_22_0 : Fin 17600 → mxxMat1) (w_25_0 : Fin 17600 → mxxMat1) (w_18_0 : mxxMat2) (w_19_0 : mxxMat1) (w_21_0 : mxxMat1) (w_23_0 : Int) (w_24_0 : mxxMat1) (w_26_0 : mxxMat1) : Prop :=
  25 ≤ 50 ∧
  MxxRuntime.sliceMatrix w_18_0 0 1 0 25 w_19_0 ∧
  0 ≤ 0 ∧
  0 < 1 ∧
  1 ≤ 1 ∧
  0 ≤ 25 ∧
  25 < 50 ∧
  50 ≤ 50 ∧
  MxxRuntime.sliceMatrix w_18_0 0 1 25 50 w_21_0 ∧
  (1100) ≠ 0 ∧
  (1100) ≠ 0 ∧
  (5) ≠ 0 ∧
  (25) ≠ 0 ∧
  (1100) ≠ 0 ∧
  (5) ≠ 0 ∧
  (25) ≠ 0 ∧
  (8800) ≠ 0 ∧
  (1100) ≠ 0 ∧
  (1100) ≠ 0 ∧
  (5) ≠ 0 ∧
  (25) ≠ 0 ∧
  (1100) ≠ 0 ∧
  (5) ≠ 0 ∧
  (25) ≠ 0 ∧
  (8800) ≠ 0 ∧
  0 ≤ w_23_0 ∧
  w_23_0 < 17600 ∧
  MxxRuntime.familyGetDynamic w_22_0 w_23_0 w_24_0 ∧
  0 ≤ w_23_0 ∧
  w_23_0 < 17600 ∧
  MxxRuntime.familyGetDynamic w_25_0 w_23_0 w_26_0 ∧
  0 ≤ 0

abbrev scope_1539.constraints_0 (backend : MxxRuntime.BackendContext) (hashModel : MxxRuntime.HashModel) (params : Params) (i_0 : Nat) (i_1 : Nat) (i_2 : Nat) (i_3 : Nat) (w_1_0 : ByteArray) (w_2_0 : Fin 35200 → Int) (w_7_0 : mxxMat1) (w_8_0 : mxxMat1) (w_9_0 : mxxMat1) (w_10_0 : mxxMat1) (w_5_0 : Int) (w_6_0 : Int) (w_11_0 : Fin 50 → mxxMat2) (w_11_1 : Fin 50 → mxxMat2) (w_12_0 : mxxMat2) (w_13_0 : mxxMat2) (w_14_0 : mxxMat2) (w_15_0 : mxxMat2) (w_16_0 : mxxMat2) (w_17_0 : mxxMat2) (w_18_0 : mxxMat2) (w_18_1 : mxxMat2) : Prop :=
  (1100) ≠ 0 ∧
  (1100) ≠ 0 ∧
  (5) ≠ 0 ∧
  (25) ≠ 0 ∧
  (1100) ≠ 0 ∧
  (5) ≠ 0 ∧
  (25) ≠ 0 ∧
  (8800) ≠ 0 ∧
  (1100) ≠ 0 ∧
  (1100) ≠ 0 ∧
  (5) ≠ 0 ∧
  (25) ≠ 0 ∧
  (1100) ≠ 0 ∧
  (5) ≠ 0 ∧
  (25) ≠ 0 ∧
  (8800) ≠ 0 ∧
  0 ≤ w_5_0 ∧
  w_5_0 < 35200 ∧
  MxxRuntime.familyGetDynamic w_2_0 w_5_0 w_6_0 ∧
  (50) = 50 ∧
  (∀ i : Fin 50, scope_927 backend hashModel params i_0 i_1 i_2 i_3 i (w_1_0, (w_6_0, (w_7_0, (w_8_0, (w_9_0, (w_10_0, ())))))) ((w_11_0 i), ((w_11_1 i), ()))) ∧
  MxxRuntime.familyGetStatic w_11_0 (0) w_12_0 ∧
  MxxRuntime.familyGetStatic w_11_0 (1) w_13_0 ∧
  MxxRuntime.familyGetStatic w_11_1 (0) w_15_0 ∧
  MxxRuntime.familyGetStatic w_11_1 (1) w_16_0 ∧
  0 ≤ (48) ∧
  MxxIR.IterRuns (fun (i : Nat) (current next : mxxMat2 × mxxMat2 × Unit) => scope_1655 backend hashModel params i_0 i_1 i_2 i_3 i (current.1, (current.2.1, (w_11_0, (w_11_1, ())))) next) (Int.toNat (48)) (w_14_0, (w_17_0, ())) (w_18_0, (w_18_1, ())) ∧
  0 ≤ 0 ∧
  0 < 1 ∧
  1 ≤ 1 ∧
  0 ≤ 0 ∧
  0 < 25

abbrev scope_1539.body (backend : MxxRuntime.BackendContext) (hashModel : MxxRuntime.HashModel) (params : Params) (i_0 : Nat) (i_1 : Nat) (i_2 : Nat) (i_3 : Nat) (inputs : (scope_1539.InputType)) (outputs : mxxMat1 × mxxMat1 × mxxMat1 × mxxMat1 × Unit) (witness : scope_1539.Witness) : Prop :=
  let _params := params
  let _backend := backend
  let w_0_0 : mxxMat1 := inputs.1
  let w_39_0 : mxxMat1 := inputs.2.1
  let w_42_0 : mxxMat1 := inputs.2.2.1
  let w_45_0 : mxxMat1 := inputs.2.2.2.1
  let w_1_0 : ByteArray := inputs.2.2.2.2.1
  let w_2_0 : Fin 35200 → Int := inputs.2.2.2.2.2.1
  let w_3_0 : Int := inputs.2.2.2.2.2.2.1
  let w_7_0 : mxxMat1 := inputs.2.2.2.2.2.2.2.1
  let w_8_0 : mxxMat1 := inputs.2.2.2.2.2.2.2.2.1
  let w_9_0 : mxxMat1 := inputs.2.2.2.2.2.2.2.2.2.1
  let w_10_0 : mxxMat1 := inputs.2.2.2.2.2.2.2.2.2.2.1
  let w_20_0 : ByteArray := inputs.2.2.2.2.2.2.2.2.2.2.2.1
  let w_22_0 : Fin 17600 → mxxMat1 := inputs.2.2.2.2.2.2.2.2.2.2.2.2.1
  let w_25_0 : Fin 17600 → mxxMat1 := inputs.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  let w_4_0 : Int := (((1 + (Int.ofNat i_3)) + (2 * (Int.fdiv (((((1 + (Int.ofNat i_2)) + (1000 * (Int.fdiv (8800) (1100)))) + ((25 * (Int.fdiv (8800) (1100))) * (Int.fdiv ((Int.fdiv ((Int.ofNat i_1)) (5))) (25)))) + ((Int.fdiv (8800) (1100)) * (Int.fmod ((Int.fdiv ((Int.ofNat i_1)) (5))) (25))))) (8800)))) + (2 * (Int.fmod (((((1 + (Int.ofNat i_2)) + (1000 * (Int.fdiv (8800) (1100)))) + ((25 * (Int.fdiv (8800) (1100))) * (Int.fdiv ((Int.fdiv ((Int.ofNat i_1)) (5))) (25)))) + ((Int.fdiv (8800) (1100)) * (Int.fmod ((Int.fdiv ((Int.ofNat i_1)) (5))) (25))))) (8800))))
  let w_5_0 : Int := (w_3_0 + w_4_0)
  let w_6_0 := witness.w_6_0
  let w_11_0 := witness.w_11_0
  let w_11_1 := witness.w_11_1
  let w_12_0 := witness.w_12_0
  let w_13_0 := witness.w_13_0
  let w_14_0 : mxxMat2 := MxxRuntime.matrixAdd w_12_0 w_13_0
  let w_15_0 := witness.w_15_0
  let w_16_0 := witness.w_16_0
  let w_17_0 : mxxMat2 := MxxRuntime.matrixAdd w_15_0 w_16_0
  let w_18_0 := witness.w_18_0
  let w_18_1 := witness.w_18_1
  let w_19_0 := witness.w_19_0
  let w_21_0 := witness.w_21_0
  let w_23_0 : Int := (((1 + (Int.ofNat i_3)) + (2 * (Int.fdiv (((((1 + (Int.ofNat i_2)) + (1000 * (Int.fdiv (8800) (1100)))) + ((25 * (Int.fdiv (8800) (1100))) * (Int.fdiv ((Int.fdiv ((Int.ofNat i_1)) (5))) (25)))) + ((Int.fdiv (8800) (1100)) * (Int.fmod ((Int.fdiv ((Int.ofNat i_1)) (5))) (25))))) (8800)))) + (2 * (Int.fmod (((((1 + (Int.ofNat i_2)) + (1000 * (Int.fdiv (8800) (1100)))) + ((25 * (Int.fdiv (8800) (1100))) * (Int.fdiv ((Int.fdiv ((Int.ofNat i_1)) (5))) (25)))) + ((Int.fdiv (8800) (1100)) * (Int.fmod ((Int.fdiv ((Int.ofNat i_1)) (5))) (25))))) (8800))))
  let w_24_0 := witness.w_24_0
  let w_26_0 := witness.w_26_0
  let w_27_0 := witness.w_27_0
  let w_28_0 := witness.w_28_0
  let w_29_0 := witness.w_29_0
  let w_29_1 := witness.w_29_1
  let w_30_0 := witness.w_30_0
  let w_31_0 := witness.w_31_0
  let w_32_0 : mxxMat2 := MxxRuntime.matrixAdd w_30_0 w_31_0
  let w_33_0 := witness.w_33_0
  let w_34_0 := witness.w_34_0
  let w_35_0 : mxxMat2 := MxxRuntime.matrixAdd w_33_0 w_34_0
  let w_36_0 := witness.w_36_0
  let w_36_1 := witness.w_36_1
  let w_37_0 := witness.w_37_0
  let w_38_0 : mxxMat1 := MxxRuntime.matrixAdd w_0_0 w_37_0
  let w_40_0 := witness.w_40_0
  let w_41_0 : mxxMat1 := MxxRuntime.matrixAdd w_39_0 w_40_0
  let w_43_0 := witness.w_43_0
  let w_44_0 : mxxMat1 := MxxRuntime.matrixAdd w_42_0 w_43_0
  let w_46_0 := witness.w_46_0
  let w_47_0 : mxxMat1 := MxxRuntime.matrixAdd w_45_0 w_46_0
  scope_1539.constraints_0 backend hashModel params i_0 i_1 i_2 i_3 w_1_0 w_2_0 w_7_0 w_8_0 w_9_0 w_10_0 w_5_0 w_6_0 w_11_0 w_11_1 w_12_0 w_13_0 w_14_0 w_15_0 w_16_0 w_17_0 w_18_0 w_18_1 ∧
    scope_1539.constraints_1 w_22_0 w_25_0 w_18_0 w_19_0 w_21_0 w_23_0 w_24_0 w_26_0 ∧
    scope_1539.constraints_2 backend hashModel params i_0 i_1 i_2 i_3 w_20_0 w_18_1 w_19_0 w_21_0 w_24_0 w_26_0 w_27_0 w_28_0 w_29_0 w_29_1 w_30_0 w_31_0 w_32_0 w_33_0 w_34_0 w_35_0 w_36_0 w_36_1 w_37_0 ∧
    scope_1539.constraints_3 w_36_0 w_36_1 w_38_0 w_40_0 w_41_0 w_43_0 w_44_0 w_46_0 w_47_0 outputs

def scope_1539 (backend : MxxRuntime.BackendContext) (hashModel : MxxRuntime.HashModel) (params : Params) (i_0 : Nat) (i_1 : Nat) (i_2 : Nat) (i_3 : Nat) (inputs : (scope_1539.InputType)) (outputs : mxxMat1 × mxxMat1 × mxxMat1 × mxxMat1 × Unit) : Prop :=
  ∃ witness : scope_1539.Witness,
    scope_1539.body backend hashModel params i_0 i_1 i_2 i_3 inputs outputs witness

abbrev scope_929.constraints_1 (backend : MxxRuntime.BackendContext) (i_4 : Nat) (w_12_0 : mxxMat1) (w_14_0 : mxxMat1) (w_0_0 : mxxMat2) (w_2_0 : Int) (w_13_0 : mxxMat3) (w_15_0 : mxxMat3) (w_16_0 : mxxMat3) (w_17_0 : mxxMat4) (w_18_0 : mxxMat4) (w_20_0 : mxxMat3) (w_21_0 : mxxMat2) (w_26_0 : mxxMat3) (w_27_0 : mxxMat2) (outputs : mxxMat2 × mxxMat2 × Unit) : Prop :=
  0 ≤ (Int.fmod ((Int.ofNat i_4)) (25)) ∧
  (Int.fmod ((Int.ofNat i_4)) (25)) < (1 + (Int.fmod ((Int.ofNat i_4)) (25))) ∧
  (1 + (Int.fmod ((Int.ofNat i_4)) (25))) ≤ 25 ∧
  MxxRuntime.sliceMatrix w_12_0 0 1 (Int.fmod ((Int.ofNat i_4)) (25)) (1 + (Int.fmod ((Int.ofNat i_4)) (25))) w_13_0 ∧
  0 ≤ 0 ∧
  0 < 1 ∧
  1 ≤ 1 ∧
  (25) ≠ 0 ∧
  (25) ≠ 0 ∧
  0 ≤ (Int.fmod ((Int.ofNat i_4)) (25)) ∧
  (Int.fmod ((Int.ofNat i_4)) (25)) < (1 + (Int.fmod ((Int.ofNat i_4)) (25))) ∧
  (1 + (Int.fmod ((Int.ofNat i_4)) (25))) ≤ 25 ∧
  MxxRuntime.sliceMatrix w_14_0 0 1 (Int.fmod ((Int.ofNat i_4)) (25)) (1 + (Int.fmod ((Int.ofNat i_4)) (25))) w_15_0 ∧
  0 ≤ w_2_0 ∧
  w_2_0 < 2 ∧
  2 = 2 ∧
  MxxRuntime.select w_2_0 [w_13_0, w_15_0] w_16_0 ∧
  MxxRuntime.gadgetDecomposeRuns backend 4096 25 w_16_0 w_17_0 ∧
  MxxRuntime.compactCenteredRebaseRuns 2048 w_17_0 w_18_0 ∧
  MxxRuntime.tensorRuns w_0_0 w_20_0 w_21_0 ∧
  MxxRuntime.tensorRuns w_0_0 w_26_0 w_27_0 ∧
  outputs = (w_21_0, (w_27_0, ()))

abbrev scope_929.constraints_0 (backend : MxxRuntime.BackendContext) (i_4 : Nat) (w_3_0 : mxxMat1) (w_5_0 : mxxMat1) (w_2_0 : Int) (w_4_0 : mxxMat3) (w_6_0 : mxxMat3) (w_7_0 : mxxMat3) (w_8_0 : mxxMat4) (w_9_0 : mxxMat4) : Prop :=
  0 ≤ ((Int.ofNat i_4)) ∧
  ((Int.ofNat i_4)) < 50 ∧
  (25) ≠ 0 ∧
  0 ≤ 0 ∧
  0 < 1 ∧
  1 ≤ 1 ∧
  (25) ≠ 0 ∧
  (25) ≠ 0 ∧
  0 ≤ (Int.fmod ((Int.ofNat i_4)) (25)) ∧
  (Int.fmod ((Int.ofNat i_4)) (25)) < (1 + (Int.fmod ((Int.ofNat i_4)) (25))) ∧
  (1 + (Int.fmod ((Int.ofNat i_4)) (25))) ≤ 25 ∧
  MxxRuntime.sliceMatrix w_3_0 0 1 (Int.fmod ((Int.ofNat i_4)) (25)) (1 + (Int.fmod ((Int.ofNat i_4)) (25))) w_4_0 ∧
  0 ≤ 0 ∧
  0 < 1 ∧
  1 ≤ 1 ∧
  (25) ≠ 0 ∧
  (25) ≠ 0 ∧
  0 ≤ (Int.fmod ((Int.ofNat i_4)) (25)) ∧
  (Int.fmod ((Int.ofNat i_4)) (25)) < (1 + (Int.fmod ((Int.ofNat i_4)) (25))) ∧
  (1 + (Int.fmod ((Int.ofNat i_4)) (25))) ≤ 25 ∧
  MxxRuntime.sliceMatrix w_5_0 0 1 (Int.fmod ((Int.ofNat i_4)) (25)) (1 + (Int.fmod ((Int.ofNat i_4)) (25))) w_6_0 ∧
  0 ≤ w_2_0 ∧
  w_2_0 < 2 ∧
  2 = 2 ∧
  MxxRuntime.select w_2_0 [w_4_0, w_6_0] w_7_0 ∧
  MxxRuntime.gadgetDecomposeRuns backend 4096 25 w_7_0 w_8_0 ∧
  MxxRuntime.compactCenteredRebaseRuns 2048 w_8_0 w_9_0 ∧
  0 ≤ 0 ∧
  0 < 1 ∧
  1 ≤ 1 ∧
  (25) ≠ 0 ∧
  (25) ≠ 0

def scope_929 (backend : MxxRuntime.BackendContext) (_ : MxxRuntime.HashModel) (params : Params) (_ : Nat) (_ : Nat) (_ : Nat) (_ : Nat) (i_4 : Nat) (inputs : mxxMat1 × mxxMat1 × mxxMat1 × mxxMat1 × mxxMat1 × mxxMat1 × mxxMat1 × mxxMat1 × Unit) (outputs : mxxMat2 × mxxMat2 × Unit) : Prop :=
  let _params := params
  let _backend := backend
  let w_1_0 : mxxMat1 := inputs.1
  let w_3_0 : mxxMat1 := inputs.2.1
  let w_5_0 : mxxMat1 := inputs.2.2.1
  let w_11_0 : mxxMat1 := inputs.2.2.2.1
  let w_12_0 : mxxMat1 := inputs.2.2.2.2.1
  let w_14_0 : mxxMat1 := inputs.2.2.2.2.2.1
  let w_22_0 : mxxMat1 := inputs.2.2.2.2.2.2.1
  let w_24_0 : mxxMat1 := inputs.2.2.2.2.2.2.2.1
  let w_0_0 : mxxMat2 := (MxxRuntime.unitRow ((Int.ofNat i_4)) : mxxMat2)
  let w_2_0 : Int := (Int.fdiv ((Int.ofNat i_4)) (25))
  ∃ (w_4_0 : mxxMat3),
    ∃ (w_6_0 : mxxMat3),
      ∃ (w_7_0 : mxxMat3),
        ∃ (w_8_0 : mxxMat4),
          ∃ (w_9_0 : mxxMat4),
            let w_10_0 : mxxMat3 := MxxRuntime.matrixMul w_1_0 w_9_0
            ∃ (w_13_0 : mxxMat3),
              ∃ (w_15_0 : mxxMat3),
                ∃ (w_16_0 : mxxMat3),
                  ∃ (w_17_0 : mxxMat4),
                    ∃ (w_18_0 : mxxMat4),
                      let w_19_0 : mxxMat3 := MxxRuntime.matrixMul w_11_0 w_18_0
                      let w_20_0 : mxxMat3 := MxxRuntime.matrixAdd w_10_0 w_19_0
                      ∃ (w_21_0 : mxxMat2),
                        let w_23_0 : mxxMat3 := MxxRuntime.matrixMul w_22_0 w_9_0
                        let w_25_0 : mxxMat3 := MxxRuntime.matrixMul w_24_0 w_18_0
                        let w_26_0 : mxxMat3 := MxxRuntime.matrixAdd w_23_0 w_25_0
                        ∃ (w_27_0 : mxxMat2),
                          scope_929.constraints_0 backend i_4 w_3_0 w_5_0 w_2_0 w_4_0 w_6_0 w_7_0 w_8_0 w_9_0 ∧
    scope_929.constraints_1 backend i_4 w_12_0 w_14_0 w_0_0 w_2_0 w_13_0 w_15_0 w_16_0 w_17_0 w_18_0 w_20_0 w_21_0 w_26_0 w_27_0 outputs

abbrev scope_1657.constraints_0 (w_1_0 : Fin 50 → mxxMat2) (w_8_0 : Fin 50 → mxxMat2) (w_4_0 : Int) (w_5_0 : mxxMat2) (w_6_0 : mxxMat2) (w_9_0 : mxxMat2) (w_10_0 : mxxMat2) (outputs : mxxMat2 × mxxMat2 × Unit) : Prop :=
  0 ≤ w_4_0 ∧
  w_4_0 < 50 ∧
  MxxRuntime.familyGetDynamic w_1_0 w_4_0 w_5_0 ∧
  0 ≤ w_4_0 ∧
  w_4_0 < 50 ∧
  MxxRuntime.familyGetDynamic w_8_0 w_4_0 w_9_0 ∧
  outputs = (w_6_0, (w_10_0, ()))

def scope_1657 (backend : MxxRuntime.BackendContext) (_ : MxxRuntime.HashModel) (params : Params) (_ : Nat) (_ : Nat) (_ : Nat) (_ : Nat) (i_4 : Nat) (inputs : mxxMat2 × mxxMat2 × (Fin 50 → mxxMat2) × (Fin 50 → mxxMat2) × Unit) (outputs : mxxMat2 × mxxMat2 × Unit) : Prop :=
  let _params := params
  let _backend := backend
  let w_0_0 : mxxMat2 := inputs.1
  let w_7_0 : mxxMat2 := inputs.2.1
  let w_1_0 : Fin 50 → mxxMat2 := inputs.2.2.1
  let w_8_0 : Fin 50 → mxxMat2 := inputs.2.2.2.1
  let w_2_0 : Int := (Int.ofNat i_4)
  let w_3_0 : Int := 2
  let w_4_0 : Int := (w_2_0 + w_3_0)
  ∃ (w_5_0 : mxxMat2),
    let w_6_0 : mxxMat2 := MxxRuntime.matrixAdd w_0_0 w_5_0
    ∃ (w_9_0 : mxxMat2),
      let w_10_0 : mxxMat2 := MxxRuntime.matrixAdd w_7_0 w_9_0
      scope_1657.constraints_0 w_1_0 w_8_0 w_4_0 w_5_0 w_6_0 w_9_0 w_10_0 outputs

abbrev scope_930.constraints_1 (backend : MxxRuntime.BackendContext) (hashModel : MxxRuntime.HashModel) (i_0 : Nat) (i_4 : Nat) (w_1_0 : ByteArray) (w_2_0 : Int) (w_14_0 : mxxMat1) (w_16_0 : mxxMat1) (w_0_0 : mxxMat2) (w_4_0 : Int) (w_15_0 : mxxMat3) (w_17_0 : mxxMat3) (w_18_0 : mxxMat3) (w_19_0 : mxxMat4) (w_20_0 : mxxMat4) (w_22_0 : mxxMat3) (w_23_0 : mxxMat2) (w_24_0 : mxxMat1) (w_26_0 : mxxMat1) (w_28_0 : mxxMat3) (w_29_0 : mxxMat2) (outputs : mxxMat2 × mxxMat2 × Unit) : Prop :=
  0 < 1 ∧
  1 ≤ 1 ∧
  (25) ≠ 0 ∧
  (25) ≠ 0 ∧
  0 ≤ (Int.fmod ((Int.ofNat i_4)) (25)) ∧
  (Int.fmod ((Int.ofNat i_4)) (25)) < (1 + (Int.fmod ((Int.ofNat i_4)) (25))) ∧
  (1 + (Int.fmod ((Int.ofNat i_4)) (25))) ≤ 25 ∧
  MxxRuntime.sliceMatrix w_14_0 0 1 (Int.fmod ((Int.ofNat i_4)) (25)) (1 + (Int.fmod ((Int.ofNat i_4)) (25))) w_15_0 ∧
  0 ≤ 0 ∧
  0 < 1 ∧
  1 ≤ 1 ∧
  (25) ≠ 0 ∧
  (25) ≠ 0 ∧
  0 ≤ (Int.fmod ((Int.ofNat i_4)) (25)) ∧
  (Int.fmod ((Int.ofNat i_4)) (25)) < (1 + (Int.fmod ((Int.ofNat i_4)) (25))) ∧
  (1 + (Int.fmod ((Int.ofNat i_4)) (25))) ≤ 25 ∧
  MxxRuntime.sliceMatrix w_16_0 0 1 (Int.fmod ((Int.ofNat i_4)) (25)) (1 + (Int.fmod ((Int.ofNat i_4)) (25))) w_17_0 ∧
  0 ≤ w_4_0 ∧
  w_4_0 < 2 ∧
  2 = 2 ∧
  MxxRuntime.select w_4_0 [w_15_0, w_17_0] w_18_0 ∧
  MxxRuntime.gadgetDecomposeRuns backend 4096 25 w_18_0 w_19_0 ∧
  MxxRuntime.compactCenteredRebaseRuns 2048 w_19_0 w_20_0 ∧
  MxxRuntime.tensorRuns w_0_0 w_22_0 w_23_0 ∧
  (2) ≠ 0 ∧
  MxxRuntime.hashSample (hashModel) ([114, 110, 115, 45, 98, 103, 103, 47, 114, 111, 111, 116, 45, 108, 117, 116, 45, 97]) ([.integer w_2_0, .bytes [100, 111, 109, 97, 105, 110], .u64Le ((Int.fdiv ((Int.ofNat i_0)) (2))), .bytes [99, 111, 109, 112, 111, 110, 101, 110, 116], .u64Le (2)]) (w_1_0) w_24_0 ∧
  (2) ≠ 0 ∧
  MxxRuntime.hashSample (hashModel) ([114, 110, 115, 45, 98, 103, 103, 47, 114, 111, 111, 116, 45, 108, 117, 116, 45, 97]) ([.integer w_2_0, .bytes [100, 111, 109, 97, 105, 110], .u64Le ((Int.fdiv ((Int.ofNat i_0)) (2))), .bytes [99, 111, 109, 112, 111, 110, 101, 110, 116], .u64Le (3)]) (w_1_0) w_26_0 ∧
  MxxRuntime.tensorRuns w_0_0 w_28_0 w_29_0 ∧
  outputs = (w_23_0, (w_29_0, ()))

abbrev scope_930.constraints_0 (backend : MxxRuntime.BackendContext) (hashModel : MxxRuntime.HashModel) (i_0 : Nat) (i_4 : Nat) (w_1_0 : ByteArray) (w_2_0 : Int) (w_5_0 : mxxMat1) (w_7_0 : mxxMat1) (w_3_0 : mxxMat1) (w_4_0 : Int) (w_6_0 : mxxMat3) (w_8_0 : mxxMat3) (w_9_0 : mxxMat3) (w_10_0 : mxxMat4) (w_11_0 : mxxMat4) (w_13_0 : mxxMat1) : Prop :=
  0 ≤ ((Int.ofNat i_4)) ∧
  ((Int.ofNat i_4)) < 50 ∧
  (2) ≠ 0 ∧
  MxxRuntime.hashSample (hashModel) ([114, 110, 115, 45, 98, 103, 103, 47, 114, 111, 111, 116, 45, 108, 117, 116, 45, 97]) ([.integer w_2_0, .bytes [100, 111, 109, 97, 105, 110], .u64Le ((Int.fdiv ((Int.ofNat i_0)) (2))), .bytes [99, 111, 109, 112, 111, 110, 101, 110, 116], .u64Le (0)]) (w_1_0) w_3_0 ∧
  (25) ≠ 0 ∧
  0 ≤ 0 ∧
  0 < 1 ∧
  1 ≤ 1 ∧
  (25) ≠ 0 ∧
  (25) ≠ 0 ∧
  0 ≤ (Int.fmod ((Int.ofNat i_4)) (25)) ∧
  (Int.fmod ((Int.ofNat i_4)) (25)) < (1 + (Int.fmod ((Int.ofNat i_4)) (25))) ∧
  (1 + (Int.fmod ((Int.ofNat i_4)) (25))) ≤ 25 ∧
  MxxRuntime.sliceMatrix w_5_0 0 1 (Int.fmod ((Int.ofNat i_4)) (25)) (1 + (Int.fmod ((Int.ofNat i_4)) (25))) w_6_0 ∧
  0 ≤ 0 ∧
  0 < 1 ∧
  1 ≤ 1 ∧
  (25) ≠ 0 ∧
  (25) ≠ 0 ∧
  0 ≤ (Int.fmod ((Int.ofNat i_4)) (25)) ∧
  (Int.fmod ((Int.ofNat i_4)) (25)) < (1 + (Int.fmod ((Int.ofNat i_4)) (25))) ∧
  (1 + (Int.fmod ((Int.ofNat i_4)) (25))) ≤ 25 ∧
  MxxRuntime.sliceMatrix w_7_0 0 1 (Int.fmod ((Int.ofNat i_4)) (25)) (1 + (Int.fmod ((Int.ofNat i_4)) (25))) w_8_0 ∧
  0 ≤ w_4_0 ∧
  w_4_0 < 2 ∧
  2 = 2 ∧
  MxxRuntime.select w_4_0 [w_6_0, w_8_0] w_9_0 ∧
  MxxRuntime.gadgetDecomposeRuns backend 4096 25 w_9_0 w_10_0 ∧
  MxxRuntime.compactCenteredRebaseRuns 2048 w_10_0 w_11_0 ∧
  (2) ≠ 0 ∧
  MxxRuntime.hashSample (hashModel) ([114, 110, 115, 45, 98, 103, 103, 47, 114, 111, 111, 116, 45, 108, 117, 116, 45, 97]) ([.integer w_2_0, .bytes [100, 111, 109, 97, 105, 110], .u64Le ((Int.fdiv ((Int.ofNat i_0)) (2))), .bytes [99, 111, 109, 112, 111, 110, 101, 110, 116], .u64Le (1)]) (w_1_0) w_13_0 ∧
  0 ≤ 0

def scope_930 (backend : MxxRuntime.BackendContext) (hashModel : MxxRuntime.HashModel) (params : Params) (i_0 : Nat) (_ : Nat) (_ : Nat) (_ : Nat) (i_4 : Nat) (inputs : ByteArray × Int × mxxMat1 × mxxMat1 × mxxMat1 × mxxMat1 × Unit) (outputs : mxxMat2 × mxxMat2 × Unit) : Prop :=
  let _params := params
  let _backend := backend
  let w_1_0 : ByteArray := inputs.1
  let w_2_0 : Int := inputs.2.1
  let w_5_0 : mxxMat1 := inputs.2.2.1
  let w_7_0 : mxxMat1 := inputs.2.2.2.1
  let w_14_0 : mxxMat1 := inputs.2.2.2.2.1
  let w_16_0 : mxxMat1 := inputs.2.2.2.2.2.1
  let w_0_0 : mxxMat2 := (MxxRuntime.unitRow ((Int.ofNat i_4)) : mxxMat2)
  ∃ (w_3_0 : mxxMat1),
    let w_4_0 : Int := (Int.fdiv ((Int.ofNat i_4)) (25))
    ∃ (w_6_0 : mxxMat3),
      ∃ (w_8_0 : mxxMat3),
        ∃ (w_9_0 : mxxMat3),
          ∃ (w_10_0 : mxxMat4),
            ∃ (w_11_0 : mxxMat4),
              let w_12_0 : mxxMat3 := MxxRuntime.matrixMul w_3_0 w_11_0
              ∃ (w_13_0 : mxxMat1),
                ∃ (w_15_0 : mxxMat3),
                  ∃ (w_17_0 : mxxMat3),
                    ∃ (w_18_0 : mxxMat3),
                      ∃ (w_19_0 : mxxMat4),
                        ∃ (w_20_0 : mxxMat4),
                          let w_21_0 : mxxMat3 := MxxRuntime.matrixMul w_13_0 w_20_0
                          let w_22_0 : mxxMat3 := MxxRuntime.matrixAdd w_12_0 w_21_0
                          ∃ (w_23_0 : mxxMat2),
                            ∃ (w_24_0 : mxxMat1),
                              let w_25_0 : mxxMat3 := MxxRuntime.matrixMul w_24_0 w_11_0
                              ∃ (w_26_0 : mxxMat1),
                                let w_27_0 : mxxMat3 := MxxRuntime.matrixMul w_26_0 w_20_0
                                let w_28_0 : mxxMat3 := MxxRuntime.matrixAdd w_25_0 w_27_0
                                ∃ (w_29_0 : mxxMat2),
                                  scope_930.constraints_0 backend hashModel i_0 i_4 w_1_0 w_2_0 w_5_0 w_7_0 w_3_0 w_4_0 w_6_0 w_8_0 w_9_0 w_10_0 w_11_0 w_13_0 ∧
    scope_930.constraints_1 backend hashModel i_0 i_4 w_1_0 w_2_0 w_14_0 w_16_0 w_0_0 w_4_0 w_15_0 w_17_0 w_18_0 w_19_0 w_20_0 w_22_0 w_23_0 w_24_0 w_26_0 w_28_0 w_29_0 outputs

abbrev scope_1658.constraints_0 (w_1_0 : Fin 50 → mxxMat2) (w_8_0 : Fin 50 → mxxMat2) (w_4_0 : Int) (w_5_0 : mxxMat2) (w_6_0 : mxxMat2) (w_9_0 : mxxMat2) (w_10_0 : mxxMat2) (outputs : mxxMat2 × mxxMat2 × Unit) : Prop :=
  0 ≤ w_4_0 ∧
  w_4_0 < 50 ∧
  MxxRuntime.familyGetDynamic w_1_0 w_4_0 w_5_0 ∧
  0 ≤ w_4_0 ∧
  w_4_0 < 50 ∧
  MxxRuntime.familyGetDynamic w_8_0 w_4_0 w_9_0 ∧
  outputs = (w_6_0, (w_10_0, ()))

def scope_1658 (backend : MxxRuntime.BackendContext) (_ : MxxRuntime.HashModel) (params : Params) (_ : Nat) (_ : Nat) (_ : Nat) (_ : Nat) (i_4 : Nat) (inputs : mxxMat2 × mxxMat2 × (Fin 50 → mxxMat2) × (Fin 50 → mxxMat2) × Unit) (outputs : mxxMat2 × mxxMat2 × Unit) : Prop :=
  let _params := params
  let _backend := backend
  let w_0_0 : mxxMat2 := inputs.1
  let w_7_0 : mxxMat2 := inputs.2.1
  let w_1_0 : Fin 50 → mxxMat2 := inputs.2.2.1
  let w_8_0 : Fin 50 → mxxMat2 := inputs.2.2.2.1
  let w_2_0 : Int := (Int.ofNat i_4)
  let w_3_0 : Int := 2
  let w_4_0 : Int := (w_2_0 + w_3_0)
  ∃ (w_5_0 : mxxMat2),
    let w_6_0 : mxxMat2 := MxxRuntime.matrixAdd w_0_0 w_5_0
    ∃ (w_9_0 : mxxMat2),
      let w_10_0 : mxxMat2 := MxxRuntime.matrixAdd w_7_0 w_9_0
      scope_1658.constraints_0 w_1_0 w_8_0 w_4_0 w_5_0 w_6_0 w_9_0 w_10_0 outputs

abbrev scope_1540.InputType : Type :=
  mxxMat1 × mxxMat1 × mxxMat1 × mxxMat1 × ByteArray × mxxMat1 × (Fin 8 → mxxMat1) × (Fin 8 → mxxMat1) × mxxMat1 × (Fin 8 → mxxMat1) × (Fin 8 → mxxMat1) × mxxMat1 × mxxMat1 × Unit

set_option genInjectivity false in
set_option genSizeOf false in
structure scope_1540.Witness where
  w_4_0 : mxxMat1
  w_7_0 : mxxMat1
  w_9_0 : mxxMat1
  w_11_0 : mxxMat1
  w_13_0 : mxxMat1
  w_15_0 : mxxMat1
  w_17_0 : mxxMat1
  w_19_0 : mxxMat1
  w_20_0 : Fin 50 → mxxMat2
  w_20_1 : Fin 50 → mxxMat2
  w_21_0 : mxxMat2
  w_22_0 : mxxMat2
  w_24_0 : mxxMat2
  w_25_0 : mxxMat2
  w_27_0 : mxxMat2
  w_27_1 : mxxMat2
  w_28_0 : mxxMat1
  w_29_0 : mxxMat1
  w_30_0 : mxxMat1
  w_31_0 : mxxMat1
  w_32_0 : Fin 50 → mxxMat2
  w_32_1 : Fin 50 → mxxMat2
  w_33_0 : mxxMat2
  w_34_0 : mxxMat2
  w_36_0 : mxxMat2
  w_37_0 : mxxMat2
  w_39_0 : mxxMat2
  w_39_1 : mxxMat2
  w_40_0 : mxxMat1
  w_43_0 : mxxMat1
  w_46_0 : mxxMat1
  w_49_0 : mxxMat1

abbrev scope_1540.constraints_3 (w_39_1 : mxxMat2) (w_41_0 : mxxMat1) (w_44_0 : mxxMat1) (w_47_0 : mxxMat1) (w_49_0 : mxxMat1) (w_50_0 : mxxMat1) (outputs : mxxMat1 × mxxMat1 × mxxMat1 × mxxMat1 × Unit) : Prop :=
  50 ≤ 50 ∧
  MxxRuntime.sliceMatrix w_39_1 0 1 25 50 w_49_0 ∧
  outputs = (w_41_0, (w_44_0, (w_47_0, (w_50_0, ()))))

abbrev scope_1540.constraints_2 (backend : MxxRuntime.BackendContext) (hashModel : MxxRuntime.HashModel) (params : Params) (i_0 : Nat) (i_1 : Nat) (i_2 : Nat) (i_3 : Nat) (w_32_0 : Fin 50 → mxxMat2) (w_32_1 : Fin 50 → mxxMat2) (w_33_0 : mxxMat2) (w_34_0 : mxxMat2) (w_35_0 : mxxMat2) (w_36_0 : mxxMat2) (w_37_0 : mxxMat2) (w_38_0 : mxxMat2) (w_39_0 : mxxMat2) (w_39_1 : mxxMat2) (w_40_0 : mxxMat1) (w_43_0 : mxxMat1) (w_46_0 : mxxMat1) : Prop :=
  MxxRuntime.familyGetStatic w_32_0 (0) w_33_0 ∧
  MxxRuntime.familyGetStatic w_32_0 (1) w_34_0 ∧
  MxxRuntime.familyGetStatic w_32_1 (0) w_36_0 ∧
  MxxRuntime.familyGetStatic w_32_1 (1) w_37_0 ∧
  0 ≤ (48) ∧
  MxxIR.IterRuns (fun (i : Nat) (current next : mxxMat2 × mxxMat2 × Unit) => scope_1658 backend hashModel params i_0 i_1 i_2 i_3 i (current.1, (current.2.1, (w_32_0, (w_32_1, ())))) next) (Int.toNat (48)) (w_35_0, (w_38_0, ())) (w_39_0, (w_39_1, ())) ∧
  0 ≤ 0 ∧
  0 < 1 ∧
  1 ≤ 1 ∧
  0 ≤ 0 ∧
  0 < 25 ∧
  25 ≤ 50 ∧
  MxxRuntime.sliceMatrix w_39_0 0 1 0 25 w_40_0 ∧
  0 ≤ 0 ∧
  0 < 1 ∧
  1 ≤ 1 ∧
  0 ≤ 25 ∧
  25 < 50 ∧
  50 ≤ 50 ∧
  MxxRuntime.sliceMatrix w_39_0 0 1 25 50 w_43_0 ∧
  0 ≤ 0 ∧
  0 < 1 ∧
  1 ≤ 1 ∧
  0 ≤ 0 ∧
  0 < 25 ∧
  25 ≤ 50 ∧
  MxxRuntime.sliceMatrix w_39_1 0 1 0 25 w_46_0 ∧
  0 ≤ 0 ∧
  0 < 1 ∧
  1 ≤ 1 ∧
  0 ≤ 25 ∧
  25 < 50

abbrev scope_1540.constraints_1 (backend : MxxRuntime.BackendContext) (hashModel : MxxRuntime.HashModel) (params : Params) (i_0 : Nat) (i_1 : Nat) (i_2 : Nat) (i_3 : Nat) (w_1_0 : ByteArray) (w_2_0 : Int) (w_20_0 : Fin 50 → mxxMat2) (w_20_1 : Fin 50 → mxxMat2) (w_23_0 : mxxMat2) (w_26_0 : mxxMat2) (w_27_0 : mxxMat2) (w_27_1 : mxxMat2) (w_28_0 : mxxMat1) (w_29_0 : mxxMat1) (w_30_0 : mxxMat1) (w_31_0 : mxxMat1) (w_32_0 : Fin 50 → mxxMat2) (w_32_1 : Fin 50 → mxxMat2) : Prop :=
  0 ≤ (48) ∧
  MxxIR.IterRuns (fun (i : Nat) (current next : mxxMat2 × mxxMat2 × Unit) => scope_1657 backend hashModel params i_0 i_1 i_2 i_3 i (current.1, (current.2.1, (w_20_0, (w_20_1, ())))) next) (Int.toNat (48)) (w_23_0, (w_26_0, ())) (w_27_0, (w_27_1, ())) ∧
  0 ≤ 0 ∧
  0 < 1 ∧
  1 ≤ 1 ∧
  0 ≤ 0 ∧
  0 < 25 ∧
  25 ≤ 50 ∧
  MxxRuntime.sliceMatrix w_27_0 0 1 0 25 w_28_0 ∧
  0 ≤ 0 ∧
  0 < 1 ∧
  1 ≤ 1 ∧
  0 ≤ 25 ∧
  25 < 50 ∧
  50 ≤ 50 ∧
  MxxRuntime.sliceMatrix w_27_0 0 1 25 50 w_29_0 ∧
  0 ≤ 0 ∧
  0 < 1 ∧
  1 ≤ 1 ∧
  0 ≤ 0 ∧
  0 < 25 ∧
  25 ≤ 50 ∧
  MxxRuntime.sliceMatrix w_27_1 0 1 0 25 w_30_0 ∧
  0 ≤ 0 ∧
  0 < 1 ∧
  1 ≤ 1 ∧
  0 ≤ 25 ∧
  25 < 50 ∧
  50 ≤ 50 ∧
  MxxRuntime.sliceMatrix w_27_1 0 1 25 50 w_31_0 ∧
  (50) = 50 ∧
  (∀ i : Fin 50, scope_930 backend hashModel params i_0 i_1 i_2 i_3 i (w_1_0, (w_2_0, (w_28_0, (w_29_0, (w_30_0, (w_31_0, ())))))) ((w_32_0 i), ((w_32_1 i), ())))

abbrev scope_1540.constraints_0 (backend : MxxRuntime.BackendContext) (hashModel : MxxRuntime.HashModel) (params : Params) (i_0 : Nat) (i_1 : Nat) (i_2 : Nat) (i_3 : Nat) (w_3_0 : mxxMat1) (w_5_0 : Fin 8 → mxxMat1) (w_8_0 : Fin 8 → mxxMat1) (w_10_0 : mxxMat1) (w_12_0 : Fin 8 → mxxMat1) (w_14_0 : Fin 8 → mxxMat1) (w_16_0 : mxxMat1) (w_18_0 : mxxMat1) (w_4_0 : mxxMat1) (w_6_0 : Int) (w_7_0 : mxxMat1) (w_9_0 : mxxMat1) (w_11_0 : mxxMat1) (w_13_0 : mxxMat1) (w_15_0 : mxxMat1) (w_17_0 : mxxMat1) (w_19_0 : mxxMat1) (w_20_0 : Fin 50 → mxxMat2) (w_20_1 : Fin 50 → mxxMat2) (w_21_0 : mxxMat2) (w_22_0 : mxxMat2) (w_24_0 : mxxMat2) (w_25_0 : mxxMat2) : Prop :=
  0 ≤ ((Int.ofNat i_3)) ∧
  ((Int.ofNat i_3)) < 8 ∧
  0 ≤ ((Int.ofNat i_3)) ∧
  ((Int.ofNat i_3)) < 8 ∧
  MxxRuntime.ringAutomorphismRuns ((MxxIR.selectInt ((Int.ofNat i_3)) [(1), (3), (5), (7), (9), (11), (13), (15)])) w_3_0 w_4_0 ∧
  0 ≤ w_6_0 ∧
  w_6_0 < 8 ∧
  MxxRuntime.familyGetDynamic w_5_0 w_6_0 w_7_0 ∧
  0 ≤ w_6_0 ∧
  w_6_0 < 8 ∧
  MxxRuntime.familyGetDynamic w_8_0 w_6_0 w_9_0 ∧
  0 ≤ ((Int.ofNat i_3)) ∧
  ((Int.ofNat i_3)) < 8 ∧
  MxxRuntime.ringAutomorphismRuns ((MxxIR.selectInt ((Int.ofNat i_3)) [(1), (3), (5), (7), (9), (11), (13), (15)])) w_10_0 w_11_0 ∧
  0 ≤ w_6_0 ∧
  w_6_0 < 8 ∧
  MxxRuntime.familyGetDynamic w_12_0 w_6_0 w_13_0 ∧
  0 ≤ w_6_0 ∧
  w_6_0 < 8 ∧
  MxxRuntime.familyGetDynamic w_14_0 w_6_0 w_15_0 ∧
  0 ≤ ((Int.ofNat i_3)) ∧
  ((Int.ofNat i_3)) < 8 ∧
  MxxRuntime.ringAutomorphismRuns ((MxxIR.selectInt ((Int.ofNat i_3)) [(1), (3), (5), (7), (9), (11), (13), (15)])) w_16_0 w_17_0 ∧
  0 ≤ ((Int.ofNat i_3)) ∧
  ((Int.ofNat i_3)) < 8 ∧
  MxxRuntime.ringAutomorphismRuns ((MxxIR.selectInt ((Int.ofNat i_3)) [(1), (3), (5), (7), (9), (11), (13), (15)])) w_18_0 w_19_0 ∧
  (50) = 50 ∧
  (∀ i : Fin 50, scope_929 backend hashModel params i_0 i_1 i_2 i_3 i (w_4_0, (w_7_0, (w_9_0, (w_11_0, (w_13_0, (w_15_0, (w_17_0, (w_19_0, ())))))))) ((w_20_0 i), ((w_20_1 i), ()))) ∧
  MxxRuntime.familyGetStatic w_20_0 (0) w_21_0 ∧
  MxxRuntime.familyGetStatic w_20_0 (1) w_22_0 ∧
  MxxRuntime.familyGetStatic w_20_1 (0) w_24_0 ∧
  MxxRuntime.familyGetStatic w_20_1 (1) w_25_0

abbrev scope_1540.body (backend : MxxRuntime.BackendContext) (hashModel : MxxRuntime.HashModel) (params : Params) (i_0 : Nat) (i_1 : Nat) (i_2 : Nat) (i_3 : Nat) (inputs : (scope_1540.InputType)) (outputs : mxxMat1 × mxxMat1 × mxxMat1 × mxxMat1 × Unit) (witness : scope_1540.Witness) : Prop :=
  let _params := params
  let _backend := backend
  let w_0_0 : mxxMat1 := inputs.1
  let w_42_0 : mxxMat1 := inputs.2.1
  let w_45_0 : mxxMat1 := inputs.2.2.1
  let w_48_0 : mxxMat1 := inputs.2.2.2.1
  let w_1_0 : ByteArray := inputs.2.2.2.2.1
  let w_3_0 : mxxMat1 := inputs.2.2.2.2.2.1
  let w_5_0 : Fin 8 → mxxMat1 := inputs.2.2.2.2.2.2.1
  let w_8_0 : Fin 8 → mxxMat1 := inputs.2.2.2.2.2.2.2.1
  let w_10_0 : mxxMat1 := inputs.2.2.2.2.2.2.2.2.1
  let w_12_0 : Fin 8 → mxxMat1 := inputs.2.2.2.2.2.2.2.2.2.1
  let w_14_0 : Fin 8 → mxxMat1 := inputs.2.2.2.2.2.2.2.2.2.2.1
  let w_16_0 : mxxMat1 := inputs.2.2.2.2.2.2.2.2.2.2.2.1
  let w_18_0 : mxxMat1 := inputs.2.2.2.2.2.2.2.2.2.2.2.2.1
  let w_2_0 : Int := (MxxIR.selectInt ((Int.ofNat i_3)) [(1), (3), (5), (7), (9), (11), (13), (15)])
  let w_4_0 := witness.w_4_0
  let w_6_0 : Int := (Int.ofNat i_3)
  let w_7_0 := witness.w_7_0
  let w_9_0 := witness.w_9_0
  let w_11_0 := witness.w_11_0
  let w_13_0 := witness.w_13_0
  let w_15_0 := witness.w_15_0
  let w_17_0 := witness.w_17_0
  let w_19_0 := witness.w_19_0
  let w_20_0 := witness.w_20_0
  let w_20_1 := witness.w_20_1
  let w_21_0 := witness.w_21_0
  let w_22_0 := witness.w_22_0
  let w_23_0 : mxxMat2 := MxxRuntime.matrixAdd w_21_0 w_22_0
  let w_24_0 := witness.w_24_0
  let w_25_0 := witness.w_25_0
  let w_26_0 : mxxMat2 := MxxRuntime.matrixAdd w_24_0 w_25_0
  let w_27_0 := witness.w_27_0
  let w_27_1 := witness.w_27_1
  let w_28_0 := witness.w_28_0
  let w_29_0 := witness.w_29_0
  let w_30_0 := witness.w_30_0
  let w_31_0 := witness.w_31_0
  let w_32_0 := witness.w_32_0
  let w_32_1 := witness.w_32_1
  let w_33_0 := witness.w_33_0
  let w_34_0 := witness.w_34_0
  let w_35_0 : mxxMat2 := MxxRuntime.matrixAdd w_33_0 w_34_0
  let w_36_0 := witness.w_36_0
  let w_37_0 := witness.w_37_0
  let w_38_0 : mxxMat2 := MxxRuntime.matrixAdd w_36_0 w_37_0
  let w_39_0 := witness.w_39_0
  let w_39_1 := witness.w_39_1
  let w_40_0 := witness.w_40_0
  let w_41_0 : mxxMat1 := MxxRuntime.matrixAdd w_0_0 w_40_0
  let w_43_0 := witness.w_43_0
  let w_44_0 : mxxMat1 := MxxRuntime.matrixAdd w_42_0 w_43_0
  let w_46_0 := witness.w_46_0
  let w_47_0 : mxxMat1 := MxxRuntime.matrixAdd w_45_0 w_46_0
  let w_49_0 := witness.w_49_0
  let w_50_0 : mxxMat1 := MxxRuntime.matrixAdd w_48_0 w_49_0
  scope_1540.constraints_0 backend hashModel params i_0 i_1 i_2 i_3 w_3_0 w_5_0 w_8_0 w_10_0 w_12_0 w_14_0 w_16_0 w_18_0 w_4_0 w_6_0 w_7_0 w_9_0 w_11_0 w_13_0 w_15_0 w_17_0 w_19_0 w_20_0 w_20_1 w_21_0 w_22_0 w_24_0 w_25_0 ∧
    scope_1540.constraints_1 backend hashModel params i_0 i_1 i_2 i_3 w_1_0 w_2_0 w_20_0 w_20_1 w_23_0 w_26_0 w_27_0 w_27_1 w_28_0 w_29_0 w_30_0 w_31_0 w_32_0 w_32_1 ∧
    scope_1540.constraints_2 backend hashModel params i_0 i_1 i_2 i_3 w_32_0 w_32_1 w_33_0 w_34_0 w_35_0 w_36_0 w_37_0 w_38_0 w_39_0 w_39_1 w_40_0 w_43_0 w_46_0 ∧
    scope_1540.constraints_3 w_39_1 w_41_0 w_44_0 w_47_0 w_49_0 w_50_0 outputs

def scope_1540 (backend : MxxRuntime.BackendContext) (hashModel : MxxRuntime.HashModel) (params : Params) (i_0 : Nat) (i_1 : Nat) (i_2 : Nat) (i_3 : Nat) (inputs : (scope_1540.InputType)) (outputs : mxxMat1 × mxxMat1 × mxxMat1 × mxxMat1 × Unit) : Prop :=
  ∃ witness : scope_1540.Witness,
    scope_1540.body backend hashModel params i_0 i_1 i_2 i_3 inputs outputs witness

abbrev scope_931.constraints_1 (backend : MxxRuntime.BackendContext) (i_4 : Nat) (w_12_0 : mxxMat1) (w_14_0 : mxxMat1) (w_0_0 : mxxMat2) (w_2_0 : Int) (w_13_0 : mxxMat3) (w_15_0 : mxxMat3) (w_16_0 : mxxMat3) (w_17_0 : mxxMat4) (w_18_0 : mxxMat4) (w_20_0 : mxxMat3) (w_21_0 : mxxMat2) (w_26_0 : mxxMat3) (w_27_0 : mxxMat2) (outputs : mxxMat2 × mxxMat2 × Unit) : Prop :=
  0 ≤ (Int.fmod ((Int.ofNat i_4)) (25)) ∧
  (Int.fmod ((Int.ofNat i_4)) (25)) < (1 + (Int.fmod ((Int.ofNat i_4)) (25))) ∧
  (1 + (Int.fmod ((Int.ofNat i_4)) (25))) ≤ 25 ∧
  MxxRuntime.sliceMatrix w_12_0 0 1 (Int.fmod ((Int.ofNat i_4)) (25)) (1 + (Int.fmod ((Int.ofNat i_4)) (25))) w_13_0 ∧
  0 ≤ 0 ∧
  0 < 1 ∧
  1 ≤ 1 ∧
  (25) ≠ 0 ∧
  (25) ≠ 0 ∧
  0 ≤ (Int.fmod ((Int.ofNat i_4)) (25)) ∧
  (Int.fmod ((Int.ofNat i_4)) (25)) < (1 + (Int.fmod ((Int.ofNat i_4)) (25))) ∧
  (1 + (Int.fmod ((Int.ofNat i_4)) (25))) ≤ 25 ∧
  MxxRuntime.sliceMatrix w_14_0 0 1 (Int.fmod ((Int.ofNat i_4)) (25)) (1 + (Int.fmod ((Int.ofNat i_4)) (25))) w_15_0 ∧
  0 ≤ w_2_0 ∧
  w_2_0 < 2 ∧
  2 = 2 ∧
  MxxRuntime.select w_2_0 [w_13_0, w_15_0] w_16_0 ∧
  MxxRuntime.gadgetDecomposeRuns backend 4096 25 w_16_0 w_17_0 ∧
  MxxRuntime.compactCenteredRebaseRuns 2048 w_17_0 w_18_0 ∧
  MxxRuntime.tensorRuns w_0_0 w_20_0 w_21_0 ∧
  MxxRuntime.tensorRuns w_0_0 w_26_0 w_27_0 ∧
  outputs = (w_21_0, (w_27_0, ()))

abbrev scope_931.constraints_0 (backend : MxxRuntime.BackendContext) (i_4 : Nat) (w_3_0 : mxxMat1) (w_5_0 : mxxMat1) (w_2_0 : Int) (w_4_0 : mxxMat3) (w_6_0 : mxxMat3) (w_7_0 : mxxMat3) (w_8_0 : mxxMat4) (w_9_0 : mxxMat4) : Prop :=
  0 ≤ ((Int.ofNat i_4)) ∧
  ((Int.ofNat i_4)) < 50 ∧
  (25) ≠ 0 ∧
  0 ≤ 0 ∧
  0 < 1 ∧
  1 ≤ 1 ∧
  (25) ≠ 0 ∧
  (25) ≠ 0 ∧
  0 ≤ (Int.fmod ((Int.ofNat i_4)) (25)) ∧
  (Int.fmod ((Int.ofNat i_4)) (25)) < (1 + (Int.fmod ((Int.ofNat i_4)) (25))) ∧
  (1 + (Int.fmod ((Int.ofNat i_4)) (25))) ≤ 25 ∧
  MxxRuntime.sliceMatrix w_3_0 0 1 (Int.fmod ((Int.ofNat i_4)) (25)) (1 + (Int.fmod ((Int.ofNat i_4)) (25))) w_4_0 ∧
  0 ≤ 0 ∧
  0 < 1 ∧
  1 ≤ 1 ∧
  (25) ≠ 0 ∧
  (25) ≠ 0 ∧
  0 ≤ (Int.fmod ((Int.ofNat i_4)) (25)) ∧
  (Int.fmod ((Int.ofNat i_4)) (25)) < (1 + (Int.fmod ((Int.ofNat i_4)) (25))) ∧
  (1 + (Int.fmod ((Int.ofNat i_4)) (25))) ≤ 25 ∧
  MxxRuntime.sliceMatrix w_5_0 0 1 (Int.fmod ((Int.ofNat i_4)) (25)) (1 + (Int.fmod ((Int.ofNat i_4)) (25))) w_6_0 ∧
  0 ≤ w_2_0 ∧
  w_2_0 < 2 ∧
  2 = 2 ∧
  MxxRuntime.select w_2_0 [w_4_0, w_6_0] w_7_0 ∧
  MxxRuntime.gadgetDecomposeRuns backend 4096 25 w_7_0 w_8_0 ∧
  MxxRuntime.compactCenteredRebaseRuns 2048 w_8_0 w_9_0 ∧
  0 ≤ 0 ∧
  0 < 1 ∧
  1 ≤ 1 ∧
  (25) ≠ 0 ∧
  (25) ≠ 0

def scope_931 (backend : MxxRuntime.BackendContext) (_ : MxxRuntime.HashModel) (params : Params) (_ : Nat) (_ : Nat) (_ : Nat) (_ : Nat) (i_4 : Nat) (inputs : mxxMat1 × mxxMat1 × mxxMat1 × mxxMat1 × mxxMat1 × mxxMat1 × mxxMat1 × mxxMat1 × Unit) (outputs : mxxMat2 × mxxMat2 × Unit) : Prop :=
  let _params := params
  let _backend := backend
  let w_1_0 : mxxMat1 := inputs.1
  let w_3_0 : mxxMat1 := inputs.2.1
  let w_5_0 : mxxMat1 := inputs.2.2.1
  let w_11_0 : mxxMat1 := inputs.2.2.2.1
  let w_12_0 : mxxMat1 := inputs.2.2.2.2.1
  let w_14_0 : mxxMat1 := inputs.2.2.2.2.2.1
  let w_22_0 : mxxMat1 := inputs.2.2.2.2.2.2.1
  let w_24_0 : mxxMat1 := inputs.2.2.2.2.2.2.2.1
  let w_0_0 : mxxMat2 := (MxxRuntime.unitRow ((Int.ofNat i_4)) : mxxMat2)
  let w_2_0 : Int := (Int.fdiv ((Int.ofNat i_4)) (25))
  ∃ (w_4_0 : mxxMat3),
    ∃ (w_6_0 : mxxMat3),
      ∃ (w_7_0 : mxxMat3),
        ∃ (w_8_0 : mxxMat4),
          ∃ (w_9_0 : mxxMat4),
            let w_10_0 : mxxMat3 := MxxRuntime.matrixMul w_1_0 w_9_0
            ∃ (w_13_0 : mxxMat3),
              ∃ (w_15_0 : mxxMat3),
                ∃ (w_16_0 : mxxMat3),
                  ∃ (w_17_0 : mxxMat4),
                    ∃ (w_18_0 : mxxMat4),
                      let w_19_0 : mxxMat3 := MxxRuntime.matrixMul w_11_0 w_18_0
                      let w_20_0 : mxxMat3 := MxxRuntime.matrixAdd w_10_0 w_19_0
                      ∃ (w_21_0 : mxxMat2),
                        let w_23_0 : mxxMat3 := MxxRuntime.matrixMul w_22_0 w_9_0
                        let w_25_0 : mxxMat3 := MxxRuntime.matrixMul w_24_0 w_18_0
                        let w_26_0 : mxxMat3 := MxxRuntime.matrixAdd w_23_0 w_25_0
                        ∃ (w_27_0 : mxxMat2),
                          scope_931.constraints_0 backend i_4 w_3_0 w_5_0 w_2_0 w_4_0 w_6_0 w_7_0 w_8_0 w_9_0 ∧
    scope_931.constraints_1 backend i_4 w_12_0 w_14_0 w_0_0 w_2_0 w_13_0 w_15_0 w_16_0 w_17_0 w_18_0 w_20_0 w_21_0 w_26_0 w_27_0 outputs

abbrev scope_1659.constraints_0 (w_1_0 : Fin 50 → mxxMat2) (w_8_0 : Fin 50 → mxxMat2) (w_4_0 : Int) (w_5_0 : mxxMat2) (w_6_0 : mxxMat2) (w_9_0 : mxxMat2) (w_10_0 : mxxMat2) (outputs : mxxMat2 × mxxMat2 × Unit) : Prop :=
  0 ≤ w_4_0 ∧
  w_4_0 < 50 ∧
  MxxRuntime.familyGetDynamic w_1_0 w_4_0 w_5_0 ∧
  0 ≤ w_4_0 ∧
  w_4_0 < 50 ∧
  MxxRuntime.familyGetDynamic w_8_0 w_4_0 w_9_0 ∧
  outputs = (w_6_0, (w_10_0, ()))

def scope_1659 (backend : MxxRuntime.BackendContext) (_ : MxxRuntime.HashModel) (params : Params) (_ : Nat) (_ : Nat) (_ : Nat) (_ : Nat) (i_4 : Nat) (inputs : mxxMat2 × mxxMat2 × (Fin 50 → mxxMat2) × (Fin 50 → mxxMat2) × Unit) (outputs : mxxMat2 × mxxMat2 × Unit) : Prop :=
  let _params := params
  let _backend := backend
  let w_0_0 : mxxMat2 := inputs.1
  let w_7_0 : mxxMat2 := inputs.2.1
  let w_1_0 : Fin 50 → mxxMat2 := inputs.2.2.1
  let w_8_0 : Fin 50 → mxxMat2 := inputs.2.2.2.1
  let w_2_0 : Int := (Int.ofNat i_4)
  let w_3_0 : Int := 2
  let w_4_0 : Int := (w_2_0 + w_3_0)
  ∃ (w_5_0 : mxxMat2),
    let w_6_0 : mxxMat2 := MxxRuntime.matrixAdd w_0_0 w_5_0
    ∃ (w_9_0 : mxxMat2),
      let w_10_0 : mxxMat2 := MxxRuntime.matrixAdd w_7_0 w_9_0
      scope_1659.constraints_0 w_1_0 w_8_0 w_4_0 w_5_0 w_6_0 w_9_0 w_10_0 outputs

abbrev scope_932.constraints_1 (backend : MxxRuntime.BackendContext) (hashModel : MxxRuntime.HashModel) (i_0 : Nat) (i_4 : Nat) (w_1_0 : ByteArray) (w_2_0 : Int) (w_14_0 : mxxMat1) (w_16_0 : mxxMat1) (w_0_0 : mxxMat2) (w_4_0 : Int) (w_15_0 : mxxMat3) (w_17_0 : mxxMat3) (w_18_0 : mxxMat3) (w_19_0 : mxxMat4) (w_20_0 : mxxMat4) (w_22_0 : mxxMat3) (w_23_0 : mxxMat2) (w_24_0 : mxxMat1) (w_26_0 : mxxMat1) (w_28_0 : mxxMat3) (w_29_0 : mxxMat2) (outputs : mxxMat2 × mxxMat2 × Unit) : Prop :=
  0 < 1 ∧
  1 ≤ 1 ∧
  (25) ≠ 0 ∧
  (25) ≠ 0 ∧
  0 ≤ (Int.fmod ((Int.ofNat i_4)) (25)) ∧
  (Int.fmod ((Int.ofNat i_4)) (25)) < (1 + (Int.fmod ((Int.ofNat i_4)) (25))) ∧
  (1 + (Int.fmod ((Int.ofNat i_4)) (25))) ≤ 25 ∧
  MxxRuntime.sliceMatrix w_14_0 0 1 (Int.fmod ((Int.ofNat i_4)) (25)) (1 + (Int.fmod ((Int.ofNat i_4)) (25))) w_15_0 ∧
  0 ≤ 0 ∧
  0 < 1 ∧
  1 ≤ 1 ∧
  (25) ≠ 0 ∧
  (25) ≠ 0 ∧
  0 ≤ (Int.fmod ((Int.ofNat i_4)) (25)) ∧
  (Int.fmod ((Int.ofNat i_4)) (25)) < (1 + (Int.fmod ((Int.ofNat i_4)) (25))) ∧
  (1 + (Int.fmod ((Int.ofNat i_4)) (25))) ≤ 25 ∧
  MxxRuntime.sliceMatrix w_16_0 0 1 (Int.fmod ((Int.ofNat i_4)) (25)) (1 + (Int.fmod ((Int.ofNat i_4)) (25))) w_17_0 ∧
  0 ≤ w_4_0 ∧
  w_4_0 < 2 ∧
  2 = 2 ∧
  MxxRuntime.select w_4_0 [w_15_0, w_17_0] w_18_0 ∧
  MxxRuntime.gadgetDecomposeRuns backend 4096 25 w_18_0 w_19_0 ∧
  MxxRuntime.compactCenteredRebaseRuns 2048 w_19_0 w_20_0 ∧
  MxxRuntime.tensorRuns w_0_0 w_22_0 w_23_0 ∧
  (2) ≠ 0 ∧
  MxxRuntime.hashSample (hashModel) ([114, 110, 115, 45, 98, 103, 103, 47, 114, 111, 111, 116, 45, 108, 117, 116, 45, 97]) ([.integer w_2_0, .bytes [100, 111, 109, 97, 105, 110], .u64Le ((Int.fdiv ((Int.ofNat i_0)) (2))), .bytes [99, 111, 109, 112, 111, 110, 101, 110, 116], .u64Le (2)]) (w_1_0) w_24_0 ∧
  (2) ≠ 0 ∧
  MxxRuntime.hashSample (hashModel) ([114, 110, 115, 45, 98, 103, 103, 47, 114, 111, 111, 116, 45, 108, 117, 116, 45, 97]) ([.integer w_2_0, .bytes [100, 111, 109, 97, 105, 110], .u64Le ((Int.fdiv ((Int.ofNat i_0)) (2))), .bytes [99, 111, 109, 112, 111, 110, 101, 110, 116], .u64Le (3)]) (w_1_0) w_26_0 ∧
  MxxRuntime.tensorRuns w_0_0 w_28_0 w_29_0 ∧
  outputs = (w_23_0, (w_29_0, ()))

abbrev scope_932.constraints_0 (backend : MxxRuntime.BackendContext) (hashModel : MxxRuntime.HashModel) (i_0 : Nat) (i_4 : Nat) (w_1_0 : ByteArray) (w_2_0 : Int) (w_5_0 : mxxMat1) (w_7_0 : mxxMat1) (w_3_0 : mxxMat1) (w_4_0 : Int) (w_6_0 : mxxMat3) (w_8_0 : mxxMat3) (w_9_0 : mxxMat3) (w_10_0 : mxxMat4) (w_11_0 : mxxMat4) (w_13_0 : mxxMat1) : Prop :=
  0 ≤ ((Int.ofNat i_4)) ∧
  ((Int.ofNat i_4)) < 50 ∧
  (2) ≠ 0 ∧
  MxxRuntime.hashSample (hashModel) ([114, 110, 115, 45, 98, 103, 103, 47, 114, 111, 111, 116, 45, 108, 117, 116, 45, 97]) ([.integer w_2_0, .bytes [100, 111, 109, 97, 105, 110], .u64Le ((Int.fdiv ((Int.ofNat i_0)) (2))), .bytes [99, 111, 109, 112, 111, 110, 101, 110, 116], .u64Le (0)]) (w_1_0) w_3_0 ∧
  (25) ≠ 0 ∧
  0 ≤ 0 ∧
  0 < 1 ∧
  1 ≤ 1 ∧
  (25) ≠ 0 ∧
  (25) ≠ 0 ∧
  0 ≤ (Int.fmod ((Int.ofNat i_4)) (25)) ∧
  (Int.fmod ((Int.ofNat i_4)) (25)) < (1 + (Int.fmod ((Int.ofNat i_4)) (25))) ∧
  (1 + (Int.fmod ((Int.ofNat i_4)) (25))) ≤ 25 ∧
  MxxRuntime.sliceMatrix w_5_0 0 1 (Int.fmod ((Int.ofNat i_4)) (25)) (1 + (Int.fmod ((Int.ofNat i_4)) (25))) w_6_0 ∧
  0 ≤ 0 ∧
  0 < 1 ∧
  1 ≤ 1 ∧
  (25) ≠ 0 ∧
  (25) ≠ 0 ∧
  0 ≤ (Int.fmod ((Int.ofNat i_4)) (25)) ∧
  (Int.fmod ((Int.ofNat i_4)) (25)) < (1 + (Int.fmod ((Int.ofNat i_4)) (25))) ∧
  (1 + (Int.fmod ((Int.ofNat i_4)) (25))) ≤ 25 ∧
  MxxRuntime.sliceMatrix w_7_0 0 1 (Int.fmod ((Int.ofNat i_4)) (25)) (1 + (Int.fmod ((Int.ofNat i_4)) (25))) w_8_0 ∧
  0 ≤ w_4_0 ∧
  w_4_0 < 2 ∧
  2 = 2 ∧
  MxxRuntime.select w_4_0 [w_6_0, w_8_0] w_9_0 ∧
  MxxRuntime.gadgetDecomposeRuns backend 4096 25 w_9_0 w_10_0 ∧
  MxxRuntime.compactCenteredRebaseRuns 2048 w_10_0 w_11_0 ∧
  (2) ≠ 0 ∧
  MxxRuntime.hashSample (hashModel) ([114, 110, 115, 45, 98, 103, 103, 47, 114, 111, 111, 116, 45, 108, 117, 116, 45, 97]) ([.integer w_2_0, .bytes [100, 111, 109, 97, 105, 110], .u64Le ((Int.fdiv ((Int.ofNat i_0)) (2))), .bytes [99, 111, 109, 112, 111, 110, 101, 110, 116], .u64Le (1)]) (w_1_0) w_13_0 ∧
  0 ≤ 0

def scope_932 (backend : MxxRuntime.BackendContext) (hashModel : MxxRuntime.HashModel) (params : Params) (i_0 : Nat) (_ : Nat) (_ : Nat) (_ : Nat) (i_4 : Nat) (inputs : ByteArray × Int × mxxMat1 × mxxMat1 × mxxMat1 × mxxMat1 × Unit) (outputs : mxxMat2 × mxxMat2 × Unit) : Prop :=
  let _params := params
  let _backend := backend
  let w_1_0 : ByteArray := inputs.1
  let w_2_0 : Int := inputs.2.1
  let w_5_0 : mxxMat1 := inputs.2.2.1
  let w_7_0 : mxxMat1 := inputs.2.2.2.1
  let w_14_0 : mxxMat1 := inputs.2.2.2.2.1
  let w_16_0 : mxxMat1 := inputs.2.2.2.2.2.1
  let w_0_0 : mxxMat2 := (MxxRuntime.unitRow ((Int.ofNat i_4)) : mxxMat2)
  ∃ (w_3_0 : mxxMat1),
    let w_4_0 : Int := (Int.fdiv ((Int.ofNat i_4)) (25))
    ∃ (w_6_0 : mxxMat3),
      ∃ (w_8_0 : mxxMat3),
        ∃ (w_9_0 : mxxMat3),
          ∃ (w_10_0 : mxxMat4),
            ∃ (w_11_0 : mxxMat4),
              let w_12_0 : mxxMat3 := MxxRuntime.matrixMul w_3_0 w_11_0
              ∃ (w_13_0 : mxxMat1),
                ∃ (w_15_0 : mxxMat3),
                  ∃ (w_17_0 : mxxMat3),
                    ∃ (w_18_0 : mxxMat3),
                      ∃ (w_19_0 : mxxMat4),
                        ∃ (w_20_0 : mxxMat4),
                          let w_21_0 : mxxMat3 := MxxRuntime.matrixMul w_13_0 w_20_0
                          let w_22_0 : mxxMat3 := MxxRuntime.matrixAdd w_12_0 w_21_0
                          ∃ (w_23_0 : mxxMat2),
                            ∃ (w_24_0 : mxxMat1),
                              let w_25_0 : mxxMat3 := MxxRuntime.matrixMul w_24_0 w_11_0
                              ∃ (w_26_0 : mxxMat1),
                                let w_27_0 : mxxMat3 := MxxRuntime.matrixMul w_26_0 w_20_0
                                let w_28_0 : mxxMat3 := MxxRuntime.matrixAdd w_25_0 w_27_0
                                ∃ (w_29_0 : mxxMat2),
                                  scope_932.constraints_0 backend hashModel i_0 i_4 w_1_0 w_2_0 w_5_0 w_7_0 w_3_0 w_4_0 w_6_0 w_8_0 w_9_0 w_10_0 w_11_0 w_13_0 ∧
    scope_932.constraints_1 backend hashModel i_0 i_4 w_1_0 w_2_0 w_14_0 w_16_0 w_0_0 w_4_0 w_15_0 w_17_0 w_18_0 w_19_0 w_20_0 w_22_0 w_23_0 w_24_0 w_26_0 w_28_0 w_29_0 outputs

abbrev scope_1660.constraints_0 (w_1_0 : Fin 50 → mxxMat2) (w_8_0 : Fin 50 → mxxMat2) (w_4_0 : Int) (w_5_0 : mxxMat2) (w_6_0 : mxxMat2) (w_9_0 : mxxMat2) (w_10_0 : mxxMat2) (outputs : mxxMat2 × mxxMat2 × Unit) : Prop :=
  0 ≤ w_4_0 ∧
  w_4_0 < 50 ∧
  MxxRuntime.familyGetDynamic w_1_0 w_4_0 w_5_0 ∧
  0 ≤ w_4_0 ∧
  w_4_0 < 50 ∧
  MxxRuntime.familyGetDynamic w_8_0 w_4_0 w_9_0 ∧
  outputs = (w_6_0, (w_10_0, ()))

def scope_1660 (backend : MxxRuntime.BackendContext) (_ : MxxRuntime.HashModel) (params : Params) (_ : Nat) (_ : Nat) (_ : Nat) (_ : Nat) (i_4 : Nat) (inputs : mxxMat2 × mxxMat2 × (Fin 50 → mxxMat2) × (Fin 50 → mxxMat2) × Unit) (outputs : mxxMat2 × mxxMat2 × Unit) : Prop :=
  let _params := params
  let _backend := backend
  let w_0_0 : mxxMat2 := inputs.1
  let w_7_0 : mxxMat2 := inputs.2.1
  let w_1_0 : Fin 50 → mxxMat2 := inputs.2.2.1
  let w_8_0 : Fin 50 → mxxMat2 := inputs.2.2.2.1
  let w_2_0 : Int := (Int.ofNat i_4)
  let w_3_0 : Int := 2
  let w_4_0 : Int := (w_2_0 + w_3_0)
  ∃ (w_5_0 : mxxMat2),
    let w_6_0 : mxxMat2 := MxxRuntime.matrixAdd w_0_0 w_5_0
    ∃ (w_9_0 : mxxMat2),
      let w_10_0 : mxxMat2 := MxxRuntime.matrixAdd w_7_0 w_9_0
      scope_1660.constraints_0 w_1_0 w_8_0 w_4_0 w_5_0 w_6_0 w_9_0 w_10_0 outputs

abbrev scope_1541.InputType : Type :=
  mxxMat1 × mxxMat1 × mxxMat1 × mxxMat1 × ByteArray × mxxMat1 × (Fin 8 → mxxMat1) × (Fin 8 → mxxMat1) × mxxMat1 × (Fin 8 → mxxMat1) × (Fin 8 → mxxMat1) × mxxMat1 × mxxMat1 × Unit

set_option genInjectivity false in
set_option genSizeOf false in
structure scope_1541.Witness where
  w_4_0 : mxxMat1
  w_7_0 : mxxMat1
  w_9_0 : mxxMat1
  w_11_0 : mxxMat1
  w_13_0 : mxxMat1
  w_15_0 : mxxMat1
  w_17_0 : mxxMat1
  w_19_0 : mxxMat1
  w_20_0 : Fin 50 → mxxMat2
  w_20_1 : Fin 50 → mxxMat2
  w_21_0 : mxxMat2
  w_22_0 : mxxMat2
  w_24_0 : mxxMat2
  w_25_0 : mxxMat2
  w_27_0 : mxxMat2
  w_27_1 : mxxMat2
  w_28_0 : mxxMat1
  w_29_0 : mxxMat1
  w_30_0 : mxxMat1
  w_31_0 : mxxMat1
  w_32_0 : Fin 50 → mxxMat2
  w_32_1 : Fin 50 → mxxMat2
  w_33_0 : mxxMat2
  w_34_0 : mxxMat2
  w_36_0 : mxxMat2
  w_37_0 : mxxMat2
  w_39_0 : mxxMat2
  w_39_1 : mxxMat2
  w_40_0 : mxxMat1
  w_43_0 : mxxMat1
  w_46_0 : mxxMat1
  w_49_0 : mxxMat1

abbrev scope_1541.constraints_3 (w_39_1 : mxxMat2) (w_41_0 : mxxMat1) (w_44_0 : mxxMat1) (w_47_0 : mxxMat1) (w_49_0 : mxxMat1) (w_50_0 : mxxMat1) (outputs : mxxMat1 × mxxMat1 × mxxMat1 × mxxMat1 × Unit) : Prop :=
  50 ≤ 50 ∧
  MxxRuntime.sliceMatrix w_39_1 0 1 25 50 w_49_0 ∧
  outputs = (w_41_0, (w_44_0, (w_47_0, (w_50_0, ()))))

abbrev scope_1541.constraints_2 (backend : MxxRuntime.BackendContext) (hashModel : MxxRuntime.HashModel) (params : Params) (i_0 : Nat) (i_1 : Nat) (i_2 : Nat) (i_3 : Nat) (w_32_0 : Fin 50 → mxxMat2) (w_32_1 : Fin 50 → mxxMat2) (w_33_0 : mxxMat2) (w_34_0 : mxxMat2) (w_35_0 : mxxMat2) (w_36_0 : mxxMat2) (w_37_0 : mxxMat2) (w_38_0 : mxxMat2) (w_39_0 : mxxMat2) (w_39_1 : mxxMat2) (w_40_0 : mxxMat1) (w_43_0 : mxxMat1) (w_46_0 : mxxMat1) : Prop :=
  MxxRuntime.familyGetStatic w_32_0 (0) w_33_0 ∧
  MxxRuntime.familyGetStatic w_32_0 (1) w_34_0 ∧
  MxxRuntime.familyGetStatic w_32_1 (0) w_36_0 ∧
  MxxRuntime.familyGetStatic w_32_1 (1) w_37_0 ∧
  0 ≤ (48) ∧
  MxxIR.IterRuns (fun (i : Nat) (current next : mxxMat2 × mxxMat2 × Unit) => scope_1660 backend hashModel params i_0 i_1 i_2 i_3 i (current.1, (current.2.1, (w_32_0, (w_32_1, ())))) next) (Int.toNat (48)) (w_35_0, (w_38_0, ())) (w_39_0, (w_39_1, ())) ∧
  0 ≤ 0 ∧
  0 < 1 ∧
  1 ≤ 1 ∧
  0 ≤ 0 ∧
  0 < 25 ∧
  25 ≤ 50 ∧
  MxxRuntime.sliceMatrix w_39_0 0 1 0 25 w_40_0 ∧
  0 ≤ 0 ∧
  0 < 1 ∧
  1 ≤ 1 ∧
  0 ≤ 25 ∧
  25 < 50 ∧
  50 ≤ 50 ∧
  MxxRuntime.sliceMatrix w_39_0 0 1 25 50 w_43_0 ∧
  0 ≤ 0 ∧
  0 < 1 ∧
  1 ≤ 1 ∧
  0 ≤ 0 ∧
  0 < 25 ∧
  25 ≤ 50 ∧
  MxxRuntime.sliceMatrix w_39_1 0 1 0 25 w_46_0 ∧
  0 ≤ 0 ∧
  0 < 1 ∧
  1 ≤ 1 ∧
  0 ≤ 25 ∧
  25 < 50

abbrev scope_1541.constraints_1 (backend : MxxRuntime.BackendContext) (hashModel : MxxRuntime.HashModel) (params : Params) (i_0 : Nat) (i_1 : Nat) (i_2 : Nat) (i_3 : Nat) (w_1_0 : ByteArray) (w_2_0 : Int) (w_20_0 : Fin 50 → mxxMat2) (w_20_1 : Fin 50 → mxxMat2) (w_23_0 : mxxMat2) (w_26_0 : mxxMat2) (w_27_0 : mxxMat2) (w_27_1 : mxxMat2) (w_28_0 : mxxMat1) (w_29_0 : mxxMat1) (w_30_0 : mxxMat1) (w_31_0 : mxxMat1) (w_32_0 : Fin 50 → mxxMat2) (w_32_1 : Fin 50 → mxxMat2) : Prop :=
  0 ≤ (48) ∧
  MxxIR.IterRuns (fun (i : Nat) (current next : mxxMat2 × mxxMat2 × Unit) => scope_1659 backend hashModel params i_0 i_1 i_2 i_3 i (current.1, (current.2.1, (w_20_0, (w_20_1, ())))) next) (Int.toNat (48)) (w_23_0, (w_26_0, ())) (w_27_0, (w_27_1, ())) ∧
  0 ≤ 0 ∧
  0 < 1 ∧
  1 ≤ 1 ∧
  0 ≤ 0 ∧
  0 < 25 ∧
  25 ≤ 50 ∧
  MxxRuntime.sliceMatrix w_27_0 0 1 0 25 w_28_0 ∧
  0 ≤ 0 ∧
  0 < 1 ∧
  1 ≤ 1 ∧
  0 ≤ 25 ∧
  25 < 50 ∧
  50 ≤ 50 ∧
  MxxRuntime.sliceMatrix w_27_0 0 1 25 50 w_29_0 ∧
  0 ≤ 0 ∧
  0 < 1 ∧
  1 ≤ 1 ∧
  0 ≤ 0 ∧
  0 < 25 ∧
  25 ≤ 50 ∧
  MxxRuntime.sliceMatrix w_27_1 0 1 0 25 w_30_0 ∧
  0 ≤ 0 ∧
  0 < 1 ∧
  1 ≤ 1 ∧
  0 ≤ 25 ∧
  25 < 50 ∧
  50 ≤ 50 ∧
  MxxRuntime.sliceMatrix w_27_1 0 1 25 50 w_31_0 ∧
  (50) = 50 ∧
  (∀ i : Fin 50, scope_932 backend hashModel params i_0 i_1 i_2 i_3 i (w_1_0, (w_2_0, (w_28_0, (w_29_0, (w_30_0, (w_31_0, ())))))) ((w_32_0 i), ((w_32_1 i), ())))

abbrev scope_1541.constraints_0 (backend : MxxRuntime.BackendContext) (hashModel : MxxRuntime.HashModel) (params : Params) (i_0 : Nat) (i_1 : Nat) (i_2 : Nat) (i_3 : Nat) (w_3_0 : mxxMat1) (w_5_0 : Fin 8 → mxxMat1) (w_8_0 : Fin 8 → mxxMat1) (w_10_0 : mxxMat1) (w_12_0 : Fin 8 → mxxMat1) (w_14_0 : Fin 8 → mxxMat1) (w_16_0 : mxxMat1) (w_18_0 : mxxMat1) (w_4_0 : mxxMat1) (w_6_0 : Int) (w_7_0 : mxxMat1) (w_9_0 : mxxMat1) (w_11_0 : mxxMat1) (w_13_0 : mxxMat1) (w_15_0 : mxxMat1) (w_17_0 : mxxMat1) (w_19_0 : mxxMat1) (w_20_0 : Fin 50 → mxxMat2) (w_20_1 : Fin 50 → mxxMat2) (w_21_0 : mxxMat2) (w_22_0 : mxxMat2) (w_24_0 : mxxMat2) (w_25_0 : mxxMat2) : Prop :=
  0 ≤ ((Int.ofNat i_3)) ∧
  ((Int.ofNat i_3)) < 8 ∧
  0 ≤ ((Int.ofNat i_3)) ∧
  ((Int.ofNat i_3)) < 8 ∧
  MxxRuntime.ringAutomorphismRuns ((MxxIR.selectInt ((Int.ofNat i_3)) [(1), (3), (5), (7), (9), (11), (13), (15)])) w_3_0 w_4_0 ∧
  0 ≤ w_6_0 ∧
  w_6_0 < 8 ∧
  MxxRuntime.familyGetDynamic w_5_0 w_6_0 w_7_0 ∧
  0 ≤ w_6_0 ∧
  w_6_0 < 8 ∧
  MxxRuntime.familyGetDynamic w_8_0 w_6_0 w_9_0 ∧
  0 ≤ ((Int.ofNat i_3)) ∧
  ((Int.ofNat i_3)) < 8 ∧
  MxxRuntime.ringAutomorphismRuns ((MxxIR.selectInt ((Int.ofNat i_3)) [(1), (3), (5), (7), (9), (11), (13), (15)])) w_10_0 w_11_0 ∧
  0 ≤ w_6_0 ∧
  w_6_0 < 8 ∧
  MxxRuntime.familyGetDynamic w_12_0 w_6_0 w_13_0 ∧
  0 ≤ w_6_0 ∧
  w_6_0 < 8 ∧
  MxxRuntime.familyGetDynamic w_14_0 w_6_0 w_15_0 ∧
  0 ≤ ((Int.ofNat i_3)) ∧
  ((Int.ofNat i_3)) < 8 ∧
  MxxRuntime.ringAutomorphismRuns ((MxxIR.selectInt ((Int.ofNat i_3)) [(1), (3), (5), (7), (9), (11), (13), (15)])) w_16_0 w_17_0 ∧
  0 ≤ ((Int.ofNat i_3)) ∧
  ((Int.ofNat i_3)) < 8 ∧
  MxxRuntime.ringAutomorphismRuns ((MxxIR.selectInt ((Int.ofNat i_3)) [(1), (3), (5), (7), (9), (11), (13), (15)])) w_18_0 w_19_0 ∧
  (50) = 50 ∧
  (∀ i : Fin 50, scope_931 backend hashModel params i_0 i_1 i_2 i_3 i (w_4_0, (w_7_0, (w_9_0, (w_11_0, (w_13_0, (w_15_0, (w_17_0, (w_19_0, ())))))))) ((w_20_0 i), ((w_20_1 i), ()))) ∧
  MxxRuntime.familyGetStatic w_20_0 (0) w_21_0 ∧
  MxxRuntime.familyGetStatic w_20_0 (1) w_22_0 ∧
  MxxRuntime.familyGetStatic w_20_1 (0) w_24_0 ∧
  MxxRuntime.familyGetStatic w_20_1 (1) w_25_0

abbrev scope_1541.body (backend : MxxRuntime.BackendContext) (hashModel : MxxRuntime.HashModel) (params : Params) (i_0 : Nat) (i_1 : Nat) (i_2 : Nat) (i_3 : Nat) (inputs : (scope_1541.InputType)) (outputs : mxxMat1 × mxxMat1 × mxxMat1 × mxxMat1 × Unit) (witness : scope_1541.Witness) : Prop :=
  let _params := params
  let _backend := backend
  let w_0_0 : mxxMat1 := inputs.1
  let w_42_0 : mxxMat1 := inputs.2.1
  let w_45_0 : mxxMat1 := inputs.2.2.1
  let w_48_0 : mxxMat1 := inputs.2.2.2.1
  let w_1_0 : ByteArray := inputs.2.2.2.2.1
  let w_3_0 : mxxMat1 := inputs.2.2.2.2.2.1
  let w_5_0 : Fin 8 → mxxMat1 := inputs.2.2.2.2.2.2.1
  let w_8_0 : Fin 8 → mxxMat1 := inputs.2.2.2.2.2.2.2.1
  let w_10_0 : mxxMat1 := inputs.2.2.2.2.2.2.2.2.1
  let w_12_0 : Fin 8 → mxxMat1 := inputs.2.2.2.2.2.2.2.2.2.1
  let w_14_0 : Fin 8 → mxxMat1 := inputs.2.2.2.2.2.2.2.2.2.2.1
  let w_16_0 : mxxMat1 := inputs.2.2.2.2.2.2.2.2.2.2.2.1
  let w_18_0 : mxxMat1 := inputs.2.2.2.2.2.2.2.2.2.2.2.2.1
  let w_2_0 : Int := (MxxIR.selectInt ((Int.ofNat i_3)) [(1), (3), (5), (7), (9), (11), (13), (15)])
  let w_4_0 := witness.w_4_0
  let w_6_0 : Int := (Int.ofNat i_3)
  let w_7_0 := witness.w_7_0
  let w_9_0 := witness.w_9_0
  let w_11_0 := witness.w_11_0
  let w_13_0 := witness.w_13_0
  let w_15_0 := witness.w_15_0
  let w_17_0 := witness.w_17_0
  let w_19_0 := witness.w_19_0
  let w_20_0 := witness.w_20_0
  let w_20_1 := witness.w_20_1
  let w_21_0 := witness.w_21_0
  let w_22_0 := witness.w_22_0
  let w_23_0 : mxxMat2 := MxxRuntime.matrixAdd w_21_0 w_22_0
  let w_24_0 := witness.w_24_0
  let w_25_0 := witness.w_25_0
  let w_26_0 : mxxMat2 := MxxRuntime.matrixAdd w_24_0 w_25_0
  let w_27_0 := witness.w_27_0
  let w_27_1 := witness.w_27_1
  let w_28_0 := witness.w_28_0
  let w_29_0 := witness.w_29_0
  let w_30_0 := witness.w_30_0
  let w_31_0 := witness.w_31_0
  let w_32_0 := witness.w_32_0
  let w_32_1 := witness.w_32_1
  let w_33_0 := witness.w_33_0
  let w_34_0 := witness.w_34_0
  let w_35_0 : mxxMat2 := MxxRuntime.matrixAdd w_33_0 w_34_0
  let w_36_0 := witness.w_36_0
  let w_37_0 := witness.w_37_0
  let w_38_0 : mxxMat2 := MxxRuntime.matrixAdd w_36_0 w_37_0
  let w_39_0 := witness.w_39_0
  let w_39_1 := witness.w_39_1
  let w_40_0 := witness.w_40_0
  let w_41_0 : mxxMat1 := MxxRuntime.matrixAdd w_0_0 w_40_0
  let w_43_0 := witness.w_43_0
  let w_44_0 : mxxMat1 := MxxRuntime.matrixAdd w_42_0 w_43_0
  let w_46_0 := witness.w_46_0
  let w_47_0 : mxxMat1 := MxxRuntime.matrixAdd w_45_0 w_46_0
  let w_49_0 := witness.w_49_0
  let w_50_0 : mxxMat1 := MxxRuntime.matrixAdd w_48_0 w_49_0
  scope_1541.constraints_0 backend hashModel params i_0 i_1 i_2 i_3 w_3_0 w_5_0 w_8_0 w_10_0 w_12_0 w_14_0 w_16_0 w_18_0 w_4_0 w_6_0 w_7_0 w_9_0 w_11_0 w_13_0 w_15_0 w_17_0 w_19_0 w_20_0 w_20_1 w_21_0 w_22_0 w_24_0 w_25_0 ∧
    scope_1541.constraints_1 backend hashModel params i_0 i_1 i_2 i_3 w_1_0 w_2_0 w_20_0 w_20_1 w_23_0 w_26_0 w_27_0 w_27_1 w_28_0 w_29_0 w_30_0 w_31_0 w_32_0 w_32_1 ∧
    scope_1541.constraints_2 backend hashModel params i_0 i_1 i_2 i_3 w_32_0 w_32_1 w_33_0 w_34_0 w_35_0 w_36_0 w_37_0 w_38_0 w_39_0 w_39_1 w_40_0 w_43_0 w_46_0 ∧
    scope_1541.constraints_3 w_39_1 w_41_0 w_44_0 w_47_0 w_49_0 w_50_0 outputs

def scope_1541 (backend : MxxRuntime.BackendContext) (hashModel : MxxRuntime.HashModel) (params : Params) (i_0 : Nat) (i_1 : Nat) (i_2 : Nat) (i_3 : Nat) (inputs : (scope_1541.InputType)) (outputs : mxxMat1 × mxxMat1 × mxxMat1 × mxxMat1 × Unit) : Prop :=
  ∃ witness : scope_1541.Witness,
    scope_1541.body backend hashModel params i_0 i_1 i_2 i_3 inputs outputs witness

abbrev scope_1308.InputType : Type :=
  mxxMat1 × mxxMat1 × mxxMat1 × mxxMat1 × ByteArray × (Fin 35200 → Int) × Int × (Fin 35200 → Int) × Int × ByteArray × (Fin 17600 → mxxMat1) × (Fin 17600 → mxxMat1) × (Fin 17600 → mxxMat1) × (Fin 17600 → mxxMat1) × (Fin 8 → mxxMat1) × (Fin 8 → mxxMat1) × (Fin 8 → mxxMat1) × (Fin 8 → mxxMat1) × (Fin 8 → mxxMat1) × (Fin 8 → mxxMat1) × (Fin 8 → mxxMat1) × (Fin 8 → mxxMat1) × Unit

set_option genInjectivity false in
set_option genSizeOf false in
structure scope_1308.Witness where
  w_8_0 : Int
  w_13_0 : Int
  w_14_0 : Fin 50 → mxxMat2
  w_14_1 : Fin 50 → mxxMat2
  w_15_0 : mxxMat2
  w_16_0 : mxxMat2
  w_18_0 : mxxMat2
  w_19_0 : mxxMat2
  w_21_0 : mxxMat2
  w_21_1 : mxxMat2
  w_22_0 : mxxMat1
  w_24_0 : mxxMat1
  w_27_0 : mxxMat1
  w_29_0 : mxxMat1
  w_30_0 : mxxMat1
  w_31_0 : mxxMat1
  w_32_0 : Fin 50 → mxxMat2
  w_32_1 : Fin 50 → mxxMat2
  w_33_0 : mxxMat2
  w_34_0 : mxxMat2
  w_36_0 : mxxMat2
  w_37_0 : mxxMat2
  w_39_0 : mxxMat2
  w_39_1 : mxxMat2
  w_40_0 : mxxMat1
  w_41_0 : mxxMat1
  w_42_0 : mxxMat1
  w_43_0 : mxxMat1
  w_44_0 : mxxMat1
  w_44_1 : mxxMat1
  w_44_2 : mxxMat1
  w_44_3 : mxxMat1
  w_45_0 : Fin 50 → mxxMat2
  w_45_1 : Fin 50 → mxxMat2
  w_46_0 : mxxMat2
  w_47_0 : mxxMat2
  w_49_0 : mxxMat2
  w_50_0 : mxxMat2
  w_52_0 : mxxMat2
  w_52_1 : mxxMat2
  w_53_0 : mxxMat1
  w_54_0 : mxxMat1
  w_57_0 : mxxMat1
  w_59_0 : mxxMat1
  w_60_0 : mxxMat1
  w_61_0 : mxxMat1
  w_62_0 : Fin 50 → mxxMat2
  w_62_1 : Fin 50 → mxxMat2
  w_63_0 : mxxMat2
  w_64_0 : mxxMat2
  w_66_0 : mxxMat2
  w_67_0 : mxxMat2
  w_69_0 : mxxMat2
  w_69_1 : mxxMat2
  w_70_0 : mxxMat1
  w_71_0 : mxxMat1
  w_72_0 : mxxMat1
  w_73_0 : mxxMat1
  w_74_0 : mxxMat1
  w_74_1 : mxxMat1
  w_74_2 : mxxMat1
  w_74_3 : mxxMat1
  w_79_0 : mxxMat1
  w_79_1 : mxxMat1
  w_79_2 : mxxMat1
  w_79_3 : mxxMat1
  w_84_0 : mxxMat1
  w_84_1 : mxxMat1
  w_84_2 : mxxMat1
  w_84_3 : mxxMat1

abbrev scope_1308.constraints_8 (w_87_0 : mxxMat1) (w_91_0 : mxxMat1) (w_95_0 : mxxMat1) (w_99_0 : mxxMat1) (outputs : mxxMat1 × mxxMat1 × mxxMat1 × mxxMat1 × Unit) : Prop :=
  (25) ≠ 0 ∧
  (8) ≠ 0 ∧
  (1100) ≠ 0 ∧
  (1100) ≠ 0 ∧
  (5) ≠ 0 ∧
  (25) ≠ 0 ∧
  (1100) ≠ 0 ∧
  (5) ≠ 0 ∧
  (25) ≠ 0 ∧
  (8) ≠ 0 ∧
  outputs = (w_87_0, (w_91_0, (w_95_0, (w_99_0, ()))))

abbrev scope_1308.constraints_7 (backend : MxxRuntime.BackendContext) (hashModel : MxxRuntime.HashModel) (params : Params) (i_0 : Nat) (i_1 : Nat) (i_2 : Nat) (w_2_0 : ByteArray) (w_4_0 : Fin 35200 → Int) (w_5_0 : Int) (w_23_0 : ByteArray) (w_55_0 : Fin 17600 → mxxMat1) (w_58_0 : Fin 17600 → mxxMat1) (w_75_0 : Fin 8 → mxxMat1) (w_76_0 : Fin 8 → mxxMat1) (w_77_0 : Fin 8 → mxxMat1) (w_78_0 : Fin 8 → mxxMat1) (w_80_0 : Fin 8 → mxxMat1) (w_81_0 : Fin 8 → mxxMat1) (w_82_0 : Fin 8 → mxxMat1) (w_83_0 : Fin 8 → mxxMat1) (w_1_0 : mxxMat1) (w_3_0 : mxxMat1) (w_44_0 : mxxMat1) (w_44_1 : mxxMat1) (w_44_2 : mxxMat1) (w_44_3 : mxxMat1) (w_69_1 : mxxMat2) (w_70_0 : mxxMat1) (w_71_0 : mxxMat1) (w_72_0 : mxxMat1) (w_73_0 : mxxMat1) (w_74_0 : mxxMat1) (w_74_1 : mxxMat1) (w_74_2 : mxxMat1) (w_74_3 : mxxMat1) (w_79_0 : mxxMat1) (w_79_1 : mxxMat1) (w_79_2 : mxxMat1) (w_79_3 : mxxMat1) (w_84_0 : mxxMat1) (w_84_1 : mxxMat1) (w_84_2 : mxxMat1) (w_84_3 : mxxMat1) : Prop :=
  0 ≤ 25 ∧
  25 < 50 ∧
  50 ≤ 50 ∧
  MxxRuntime.sliceMatrix w_69_1 0 1 25 50 w_73_0 ∧
  0 ≤ (1) ∧
  MxxIR.IterRuns (fun (i : Nat) (current next : mxxMat1 × mxxMat1 × mxxMat1 × mxxMat1 × Unit) => scope_1539 backend hashModel params i_0 i_1 i_2 i (current.1, (current.2.1, (current.2.2.1, (current.2.2.2.1, (w_2_0, (w_4_0, (w_5_0, (w_44_0, (w_44_1, (w_44_2, (w_44_3, (w_23_0, (w_55_0, (w_58_0, ())))))))))))))) next) (Int.toNat (1)) (w_70_0, (w_71_0, (w_72_0, (w_73_0, ())))) (w_74_0, (w_74_1, (w_74_2, (w_74_3, ())))) ∧
  0 ≤ (8) ∧
  MxxIR.IterRuns (fun (i : Nat) (current next : mxxMat1 × mxxMat1 × mxxMat1 × mxxMat1 × Unit) => scope_1540 backend hashModel params i_0 i_1 i_2 i (current.1, (current.2.1, (current.2.2.1, (current.2.2.2.1, (w_2_0, (w_74_0, (w_75_0, (w_76_0, (w_74_1, (w_77_0, (w_78_0, (w_74_2, (w_74_3, ()))))))))))))) next) (Int.toNat (8)) (w_3_0, (w_3_0, (w_3_0, (w_3_0, ())))) (w_79_0, (w_79_1, (w_79_2, (w_79_3, ())))) ∧
  0 ≤ (8) ∧
  MxxIR.IterRuns (fun (i : Nat) (current next : mxxMat1 × mxxMat1 × mxxMat1 × mxxMat1 × Unit) => scope_1541 backend hashModel params i_0 i_1 i_2 i (current.1, (current.2.1, (current.2.2.1, (current.2.2.2.1, (w_2_0, (w_79_0, (w_80_0, (w_81_0, (w_79_1, (w_82_0, (w_83_0, (w_79_2, (w_79_3, ()))))))))))))) next) (Int.toNat (8)) (w_1_0, (w_1_0, (w_1_0, (w_1_0, ())))) (w_84_0, (w_84_1, (w_84_2, (w_84_3, ())))) ∧
  (1100) ≠ 0 ∧
  (1100) ≠ 0 ∧
  (5) ≠ 0 ∧
  (25) ≠ 0 ∧
  (1100) ≠ 0 ∧
  (5) ≠ 0 ∧
  (25) ≠ 0 ∧
  (8) ≠ 0 ∧
  (1100) ≠ 0 ∧
  (1100) ≠ 0 ∧
  (5) ≠ 0 ∧
  (25) ≠ 0 ∧
  (1100) ≠ 0 ∧
  (5) ≠ 0 ∧
  (25) ≠ 0 ∧
  (8) ≠ 0 ∧
  (1100) ≠ 0 ∧
  (1100) ≠ 0 ∧
  (5) ≠ 0 ∧
  (25) ≠ 0 ∧
  (1100) ≠ 0 ∧
  (5) ≠ 0

abbrev scope_1308.constraints_6 (backend : MxxRuntime.BackendContext) (hashModel : MxxRuntime.HashModel) (params : Params) (i_0 : Nat) (i_1 : Nat) (i_2 : Nat) (w_23_0 : ByteArray) (w_53_0 : mxxMat1) (w_54_0 : mxxMat1) (w_57_0 : mxxMat1) (w_59_0 : mxxMat1) (w_60_0 : mxxMat1) (w_61_0 : mxxMat1) (w_62_0 : Fin 50 → mxxMat2) (w_62_1 : Fin 50 → mxxMat2) (w_63_0 : mxxMat2) (w_64_0 : mxxMat2) (w_65_0 : mxxMat2) (w_66_0 : mxxMat2) (w_67_0 : mxxMat2) (w_68_0 : mxxMat2) (w_69_0 : mxxMat2) (w_69_1 : mxxMat2) (w_70_0 : mxxMat1) (w_71_0 : mxxMat1) (w_72_0 : mxxMat1) : Prop :=
  (50) = 50 ∧
  (∀ i : Fin 50, scope_816 backend hashModel params i_0 i_1 i_2 i (w_53_0, (w_23_0, (w_54_0, (w_57_0, (w_59_0, (w_60_0, (w_61_0, ()))))))) ((w_62_0 i), ((w_62_1 i), ()))) ∧
  MxxRuntime.familyGetStatic w_62_0 (0) w_63_0 ∧
  MxxRuntime.familyGetStatic w_62_0 (1) w_64_0 ∧
  MxxRuntime.familyGetStatic w_62_1 (0) w_66_0 ∧
  MxxRuntime.familyGetStatic w_62_1 (1) w_67_0 ∧
  0 ≤ (48) ∧
  MxxIR.IterRuns (fun (i : Nat) (current next : mxxMat2 × mxxMat2 × Unit) => scope_1538 backend hashModel params i_0 i_1 i_2 i (current.1, (current.2.1, (w_62_0, (w_62_1, ())))) next) (Int.toNat (48)) (w_65_0, (w_68_0, ())) (w_69_0, (w_69_1, ())) ∧
  0 ≤ 0 ∧
  0 < 1 ∧
  1 ≤ 1 ∧
  0 ≤ 0 ∧
  0 < 25 ∧
  25 ≤ 50 ∧
  MxxRuntime.sliceMatrix w_69_0 0 1 0 25 w_70_0 ∧
  0 ≤ 0 ∧
  0 < 1 ∧
  1 ≤ 1 ∧
  0 ≤ 25 ∧
  25 < 50 ∧
  50 ≤ 50 ∧
  MxxRuntime.sliceMatrix w_69_0 0 1 25 50 w_71_0 ∧
  0 ≤ 0 ∧
  0 < 1 ∧
  1 ≤ 1 ∧
  0 ≤ 0 ∧
  0 < 25 ∧
  25 ≤ 50 ∧
  MxxRuntime.sliceMatrix w_69_1 0 1 0 25 w_72_0 ∧
  0 ≤ 0 ∧
  0 < 1 ∧
  1 ≤ 1

abbrev scope_1308.constraints_5 (w_55_0 : Fin 17600 → mxxMat1) (w_58_0 : Fin 17600 → mxxMat1) (w_52_1 : mxxMat2) (w_56_0 : Int) (w_57_0 : mxxMat1) (w_59_0 : mxxMat1) (w_60_0 : mxxMat1) (w_61_0 : mxxMat1) : Prop :=
  (1100) ≠ 0 ∧
  (5) ≠ 0 ∧
  (25) ≠ 0 ∧
  (8800) ≠ 0 ∧
  (1100) ≠ 0 ∧
  (1100) ≠ 0 ∧
  (5) ≠ 0 ∧
  (25) ≠ 0 ∧
  (1100) ≠ 0 ∧
  (5) ≠ 0 ∧
  (25) ≠ 0 ∧
  (8800) ≠ 0 ∧
  0 ≤ w_56_0 ∧
  w_56_0 < 17600 ∧
  MxxRuntime.familyGetDynamic w_55_0 w_56_0 w_57_0 ∧
  0 ≤ w_56_0 ∧
  w_56_0 < 17600 ∧
  MxxRuntime.familyGetDynamic w_58_0 w_56_0 w_59_0 ∧
  0 ≤ 0 ∧
  0 < 1 ∧
  1 ≤ 1 ∧
  0 ≤ 0 ∧
  0 < 25 ∧
  25 ≤ 50 ∧
  MxxRuntime.sliceMatrix w_52_1 0 1 0 25 w_60_0 ∧
  0 ≤ 0 ∧
  0 < 1 ∧
  1 ≤ 1 ∧
  0 ≤ 25 ∧
  25 < 50 ∧
  50 ≤ 50 ∧
  MxxRuntime.sliceMatrix w_52_1 0 1 25 50 w_61_0

abbrev scope_1308.constraints_4 (backend : MxxRuntime.BackendContext) (hashModel : MxxRuntime.HashModel) (params : Params) (i_0 : Nat) (i_1 : Nat) (i_2 : Nat) (w_2_0 : ByteArray) (w_9_0 : Fin 35200 → Int) (w_10_0 : Int) (w_23_0 : ByteArray) (w_25_0 : Fin 17600 → mxxMat1) (w_28_0 : Fin 17600 → mxxMat1) (w_8_0 : Int) (w_39_1 : mxxMat2) (w_40_0 : mxxMat1) (w_41_0 : mxxMat1) (w_42_0 : mxxMat1) (w_43_0 : mxxMat1) (w_44_0 : mxxMat1) (w_44_1 : mxxMat1) (w_44_2 : mxxMat1) (w_44_3 : mxxMat1) (w_45_0 : Fin 50 → mxxMat2) (w_45_1 : Fin 50 → mxxMat2) (w_46_0 : mxxMat2) (w_47_0 : mxxMat2) (w_48_0 : mxxMat2) (w_49_0 : mxxMat2) (w_50_0 : mxxMat2) (w_51_0 : mxxMat2) (w_52_0 : mxxMat2) (w_52_1 : mxxMat2) (w_53_0 : mxxMat1) (w_54_0 : mxxMat1) : Prop :=
  0 ≤ 25 ∧
  25 < 50 ∧
  50 ≤ 50 ∧
  MxxRuntime.sliceMatrix w_39_1 0 1 25 50 w_43_0 ∧
  0 ≤ (1) ∧
  MxxIR.IterRuns (fun (i : Nat) (current next : mxxMat1 × mxxMat1 × mxxMat1 × mxxMat1 × Unit) => scope_1536 backend hashModel params i_0 i_1 i_2 i (current.1, (current.2.1, (current.2.2.1, (current.2.2.2.1, (w_2_0, (w_9_0, (w_10_0, (w_23_0, (w_25_0, (w_28_0, ())))))))))) next) (Int.toNat (1)) (w_40_0, (w_41_0, (w_42_0, (w_43_0, ())))) (w_44_0, (w_44_1, (w_44_2, (w_44_3, ())))) ∧
  (50) = 50 ∧
  (∀ i : Fin 50, scope_815 backend hashModel params i_0 i_1 i_2 i (w_2_0, (w_8_0, (w_44_0, (w_44_1, (w_44_2, (w_44_3, ())))))) ((w_45_0 i), ((w_45_1 i), ()))) ∧
  MxxRuntime.familyGetStatic w_45_0 (0) w_46_0 ∧
  MxxRuntime.familyGetStatic w_45_0 (1) w_47_0 ∧
  MxxRuntime.familyGetStatic w_45_1 (0) w_49_0 ∧
  MxxRuntime.familyGetStatic w_45_1 (1) w_50_0 ∧
  0 ≤ (48) ∧
  MxxIR.IterRuns (fun (i : Nat) (current next : mxxMat2 × mxxMat2 × Unit) => scope_1537 backend hashModel params i_0 i_1 i_2 i (current.1, (current.2.1, (w_45_0, (w_45_1, ())))) next) (Int.toNat (48)) (w_48_0, (w_51_0, ())) (w_52_0, (w_52_1, ())) ∧
  0 ≤ 0 ∧
  0 < 1 ∧
  1 ≤ 1 ∧
  0 ≤ 0 ∧
  0 < 25 ∧
  25 ≤ 50 ∧
  MxxRuntime.sliceMatrix w_52_0 0 1 0 25 w_53_0 ∧
  0 ≤ 0 ∧
  0 < 1 ∧
  1 ≤ 1 ∧
  0 ≤ 25 ∧
  25 < 50 ∧
  50 ≤ 50 ∧
  MxxRuntime.sliceMatrix w_52_0 0 1 25 50 w_54_0 ∧
  (1100) ≠ 0 ∧
  (1100) ≠ 0 ∧
  (5) ≠ 0 ∧
  (25) ≠ 0

abbrev scope_1308.constraints_3 (backend : MxxRuntime.BackendContext) (hashModel : MxxRuntime.HashModel) (params : Params) (i_0 : Nat) (i_1 : Nat) (i_2 : Nat) (w_23_0 : ByteArray) (w_22_0 : mxxMat1) (w_24_0 : mxxMat1) (w_27_0 : mxxMat1) (w_29_0 : mxxMat1) (w_30_0 : mxxMat1) (w_31_0 : mxxMat1) (w_32_0 : Fin 50 → mxxMat2) (w_32_1 : Fin 50 → mxxMat2) (w_33_0 : mxxMat2) (w_34_0 : mxxMat2) (w_35_0 : mxxMat2) (w_36_0 : mxxMat2) (w_37_0 : mxxMat2) (w_38_0 : mxxMat2) (w_39_0 : mxxMat2) (w_39_1 : mxxMat2) (w_40_0 : mxxMat1) (w_41_0 : mxxMat1) (w_42_0 : mxxMat1) : Prop :=
  (50) = 50 ∧
  (∀ i : Fin 50, scope_814 backend hashModel params i_0 i_1 i_2 i (w_22_0, (w_23_0, (w_24_0, (w_27_0, (w_29_0, (w_30_0, (w_31_0, ()))))))) ((w_32_0 i), ((w_32_1 i), ()))) ∧
  MxxRuntime.familyGetStatic w_32_0 (0) w_33_0 ∧
  MxxRuntime.familyGetStatic w_32_0 (1) w_34_0 ∧
  MxxRuntime.familyGetStatic w_32_1 (0) w_36_0 ∧
  MxxRuntime.familyGetStatic w_32_1 (1) w_37_0 ∧
  0 ≤ (48) ∧
  MxxIR.IterRuns (fun (i : Nat) (current next : mxxMat2 × mxxMat2 × Unit) => scope_1535 backend hashModel params i_0 i_1 i_2 i (current.1, (current.2.1, (w_32_0, (w_32_1, ())))) next) (Int.toNat (48)) (w_35_0, (w_38_0, ())) (w_39_0, (w_39_1, ())) ∧
  0 ≤ 0 ∧
  0 < 1 ∧
  1 ≤ 1 ∧
  0 ≤ 0 ∧
  0 < 25 ∧
  25 ≤ 50 ∧
  MxxRuntime.sliceMatrix w_39_0 0 1 0 25 w_40_0 ∧
  0 ≤ 0 ∧
  0 < 1 ∧
  1 ≤ 1 ∧
  0 ≤ 25 ∧
  25 < 50 ∧
  50 ≤ 50 ∧
  MxxRuntime.sliceMatrix w_39_0 0 1 25 50 w_41_0 ∧
  0 ≤ 0 ∧
  0 < 1 ∧
  1 ≤ 1 ∧
  0 ≤ 0 ∧
  0 < 25 ∧
  25 ≤ 50 ∧
  MxxRuntime.sliceMatrix w_39_1 0 1 0 25 w_42_0 ∧
  0 ≤ 0 ∧
  0 < 1 ∧
  1 ≤ 1

abbrev scope_1308.constraints_2 (w_25_0 : Fin 17600 → mxxMat1) (w_28_0 : Fin 17600 → mxxMat1) (w_21_1 : mxxMat2) (w_26_0 : Int) (w_27_0 : mxxMat1) (w_29_0 : mxxMat1) (w_30_0 : mxxMat1) (w_31_0 : mxxMat1) : Prop :=
  (1100) ≠ 0 ∧
  (5) ≠ 0 ∧
  (25) ≠ 0 ∧
  (8800) ≠ 0 ∧
  (1100) ≠ 0 ∧
  (1100) ≠ 0 ∧
  (5) ≠ 0 ∧
  (25) ≠ 0 ∧
  (1100) ≠ 0 ∧
  (5) ≠ 0 ∧
  (25) ≠ 0 ∧
  (8800) ≠ 0 ∧
  0 ≤ w_26_0 ∧
  w_26_0 < 17600 ∧
  MxxRuntime.familyGetDynamic w_25_0 w_26_0 w_27_0 ∧
  0 ≤ w_26_0 ∧
  w_26_0 < 17600 ∧
  MxxRuntime.familyGetDynamic w_28_0 w_26_0 w_29_0 ∧
  0 ≤ 0 ∧
  0 < 1 ∧
  1 ≤ 1 ∧
  0 ≤ 0 ∧
  0 < 25 ∧
  25 ≤ 50 ∧
  MxxRuntime.sliceMatrix w_21_1 0 1 0 25 w_30_0 ∧
  0 ≤ 0 ∧
  0 < 1 ∧
  1 ≤ 1 ∧
  0 ≤ 25 ∧
  25 < 50 ∧
  50 ≤ 50 ∧
  MxxRuntime.sliceMatrix w_21_1 0 1 25 50 w_31_0

abbrev scope_1308.constraints_1 (backend : MxxRuntime.BackendContext) (hashModel : MxxRuntime.HashModel) (params : Params) (i_0 : Nat) (i_1 : Nat) (i_2 : Nat) (w_2_0 : ByteArray) (w_9_0 : Fin 35200 → Int) (w_12_0 : Int) (w_13_0 : Int) (w_14_0 : Fin 50 → mxxMat2) (w_14_1 : Fin 50 → mxxMat2) (w_15_0 : mxxMat2) (w_16_0 : mxxMat2) (w_17_0 : mxxMat2) (w_18_0 : mxxMat2) (w_19_0 : mxxMat2) (w_20_0 : mxxMat2) (w_21_0 : mxxMat2) (w_21_1 : mxxMat2) (w_22_0 : mxxMat1) (w_24_0 : mxxMat1) : Prop :=
  (5) ≠ 0 ∧
  (25) ≠ 0 ∧
  (8800) ≠ 0 ∧
  0 ≤ w_12_0 ∧
  w_12_0 < 35200 ∧
  MxxRuntime.familyGetDynamic w_9_0 w_12_0 w_13_0 ∧
  (50) = 50 ∧
  (∀ i : Fin 50, scope_813 backend hashModel params i_0 i_1 i_2 i (w_2_0, (w_13_0, ())) ((w_14_0 i), ((w_14_1 i), ()))) ∧
  MxxRuntime.familyGetStatic w_14_0 (0) w_15_0 ∧
  MxxRuntime.familyGetStatic w_14_0 (1) w_16_0 ∧
  MxxRuntime.familyGetStatic w_14_1 (0) w_18_0 ∧
  MxxRuntime.familyGetStatic w_14_1 (1) w_19_0 ∧
  0 ≤ (48) ∧
  MxxIR.IterRuns (fun (i : Nat) (current next : mxxMat2 × mxxMat2 × Unit) => scope_1534 backend hashModel params i_0 i_1 i_2 i (current.1, (current.2.1, (w_14_0, (w_14_1, ())))) next) (Int.toNat (48)) (w_17_0, (w_20_0, ())) (w_21_0, (w_21_1, ())) ∧
  0 ≤ 0 ∧
  0 < 1 ∧
  1 ≤ 1 ∧
  0 ≤ 0 ∧
  0 < 25 ∧
  25 ≤ 50 ∧
  MxxRuntime.sliceMatrix w_21_0 0 1 0 25 w_22_0 ∧
  0 ≤ 0 ∧
  0 < 1 ∧
  1 ≤ 1 ∧
  0 ≤ 25 ∧
  25 < 50 ∧
  50 ≤ 50 ∧
  MxxRuntime.sliceMatrix w_21_0 0 1 25 50 w_24_0 ∧
  (1100) ≠ 0 ∧
  (1100) ≠ 0 ∧
  (5) ≠ 0 ∧
  (25) ≠ 0

abbrev scope_1308.constraints_0 (w_4_0 : Fin 35200 → Int) (w_7_0 : Int) (w_8_0 : Int) : Prop :=
  (1100) ≠ 0 ∧
  (1100) ≠ 0 ∧
  (5) ≠ 0 ∧
  (25) ≠ 0 ∧
  (1100) ≠ 0 ∧
  (5) ≠ 0 ∧
  (25) ≠ 0 ∧
  (8800) ≠ 0 ∧
  (1100) ≠ 0 ∧
  (1100) ≠ 0 ∧
  (5) ≠ 0 ∧
  (25) ≠ 0 ∧
  (1100) ≠ 0 ∧
  (5) ≠ 0 ∧
  (25) ≠ 0 ∧
  (8800) ≠ 0 ∧
  0 ≤ w_7_0 ∧
  w_7_0 < 35200 ∧
  MxxRuntime.familyGetDynamic w_4_0 w_7_0 w_8_0 ∧
  (1100) ≠ 0 ∧
  (1100) ≠ 0 ∧
  (5) ≠ 0 ∧
  (25) ≠ 0 ∧
  (1100) ≠ 0 ∧
  (5) ≠ 0 ∧
  (25) ≠ 0 ∧
  (8800) ≠ 0 ∧
  (1100) ≠ 0 ∧
  (1100) ≠ 0 ∧
  (5) ≠ 0 ∧
  (25) ≠ 0 ∧
  (1100) ≠ 0

abbrev scope_1308.body (backend : MxxRuntime.BackendContext) (hashModel : MxxRuntime.HashModel) (params : Params) (i_0 : Nat) (i_1 : Nat) (i_2 : Nat) (inputs : (scope_1308.InputType)) (outputs : mxxMat1 × mxxMat1 × mxxMat1 × mxxMat1 × Unit) (witness : scope_1308.Witness) : Prop :=
  let _params := params
  let _backend := backend
  let w_0_0 : mxxMat1 := inputs.1
  let w_88_0 : mxxMat1 := inputs.2.1
  let w_92_0 : mxxMat1 := inputs.2.2.1
  let w_96_0 : mxxMat1 := inputs.2.2.2.1
  let w_2_0 : ByteArray := inputs.2.2.2.2.1
  let w_4_0 : Fin 35200 → Int := inputs.2.2.2.2.2.1
  let w_5_0 : Int := inputs.2.2.2.2.2.2.1
  let w_9_0 : Fin 35200 → Int := inputs.2.2.2.2.2.2.2.1
  let w_10_0 : Int := inputs.2.2.2.2.2.2.2.2.1
  let w_23_0 : ByteArray := inputs.2.2.2.2.2.2.2.2.2.1
  let w_25_0 : Fin 17600 → mxxMat1 := inputs.2.2.2.2.2.2.2.2.2.2.1
  let w_28_0 : Fin 17600 → mxxMat1 := inputs.2.2.2.2.2.2.2.2.2.2.2.1
  let w_55_0 : Fin 17600 → mxxMat1 := inputs.2.2.2.2.2.2.2.2.2.2.2.2.1
  let w_58_0 : Fin 17600 → mxxMat1 := inputs.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  let w_75_0 : Fin 8 → mxxMat1 := inputs.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  let w_76_0 : Fin 8 → mxxMat1 := inputs.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  let w_77_0 : Fin 8 → mxxMat1 := inputs.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  let w_78_0 : Fin 8 → mxxMat1 := inputs.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  let w_80_0 : Fin 8 → mxxMat1 := inputs.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  let w_81_0 : Fin 8 → mxxMat1 := inputs.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  let w_82_0 : Fin 8 → mxxMat1 := inputs.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  let w_83_0 : Fin 8 → mxxMat1 := inputs.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  let w_1_0 : mxxMat1 := (0 : mxxMat1)
  let w_3_0 : mxxMat1 := (0 : mxxMat1)
  let w_6_0 : Int := ((2 * (Int.fdiv (((((1 + (Int.ofNat i_2)) + (1000 * (Int.fdiv (8800) (1100)))) + ((25 * (Int.fdiv (8800) (1100))) * (Int.fdiv ((Int.fdiv ((Int.ofNat i_1)) (5))) (25)))) + ((Int.fdiv (8800) (1100)) * (Int.fmod ((Int.fdiv ((Int.ofNat i_1)) (5))) (25))))) (8800))) + (2 * (Int.fmod (((((1 + (Int.ofNat i_2)) + (1000 * (Int.fdiv (8800) (1100)))) + ((25 * (Int.fdiv (8800) (1100))) * (Int.fdiv ((Int.fdiv ((Int.ofNat i_1)) (5))) (25)))) + ((Int.fdiv (8800) (1100)) * (Int.fmod ((Int.fdiv ((Int.ofNat i_1)) (5))) (25))))) (8800))))
  let w_7_0 : Int := (w_5_0 + w_6_0)
  let w_8_0 := witness.w_8_0
  let w_11_0 : Int := ((2 * (Int.fdiv (((((1 + (Int.ofNat i_2)) + (1000 * (Int.fdiv (8800) (1100)))) + ((25 * (Int.fdiv (8800) (1100))) * (Int.fdiv ((Int.fdiv ((Int.ofNat i_1)) (5))) (25)))) + ((Int.fdiv (8800) (1100)) * (Int.fmod ((Int.fdiv ((Int.ofNat i_1)) (5))) (25))))) (8800))) + (2 * (Int.fmod (((((1 + (Int.ofNat i_2)) + (1000 * (Int.fdiv (8800) (1100)))) + ((25 * (Int.fdiv (8800) (1100))) * (Int.fdiv ((Int.fdiv ((Int.ofNat i_1)) (5))) (25)))) + ((Int.fdiv (8800) (1100)) * (Int.fmod ((Int.fdiv ((Int.ofNat i_1)) (5))) (25))))) (8800))))
  let w_12_0 : Int := (w_10_0 + w_11_0)
  let w_13_0 := witness.w_13_0
  let w_14_0 := witness.w_14_0
  let w_14_1 := witness.w_14_1
  let w_15_0 := witness.w_15_0
  let w_16_0 := witness.w_16_0
  let w_17_0 : mxxMat2 := MxxRuntime.matrixAdd w_15_0 w_16_0
  let w_18_0 := witness.w_18_0
  let w_19_0 := witness.w_19_0
  let w_20_0 : mxxMat2 := MxxRuntime.matrixAdd w_18_0 w_19_0
  let w_21_0 := witness.w_21_0
  let w_21_1 := witness.w_21_1
  let w_22_0 := witness.w_22_0
  let w_24_0 := witness.w_24_0
  let w_26_0 : Int := ((2 * (Int.fdiv (((((1 + (Int.ofNat i_2)) + (1000 * (Int.fdiv (8800) (1100)))) + ((25 * (Int.fdiv (8800) (1100))) * (Int.fdiv ((Int.fdiv ((Int.ofNat i_1)) (5))) (25)))) + ((Int.fdiv (8800) (1100)) * (Int.fmod ((Int.fdiv ((Int.ofNat i_1)) (5))) (25))))) (8800))) + (2 * (Int.fmod (((((1 + (Int.ofNat i_2)) + (1000 * (Int.fdiv (8800) (1100)))) + ((25 * (Int.fdiv (8800) (1100))) * (Int.fdiv ((Int.fdiv ((Int.ofNat i_1)) (5))) (25)))) + ((Int.fdiv (8800) (1100)) * (Int.fmod ((Int.fdiv ((Int.ofNat i_1)) (5))) (25))))) (8800))))
  let w_27_0 := witness.w_27_0
  let w_29_0 := witness.w_29_0
  let w_30_0 := witness.w_30_0
  let w_31_0 := witness.w_31_0
  let w_32_0 := witness.w_32_0
  let w_32_1 := witness.w_32_1
  let w_33_0 := witness.w_33_0
  let w_34_0 := witness.w_34_0
  let w_35_0 : mxxMat2 := MxxRuntime.matrixAdd w_33_0 w_34_0
  let w_36_0 := witness.w_36_0
  let w_37_0 := witness.w_37_0
  let w_38_0 : mxxMat2 := MxxRuntime.matrixAdd w_36_0 w_37_0
  let w_39_0 := witness.w_39_0
  let w_39_1 := witness.w_39_1
  let w_40_0 := witness.w_40_0
  let w_41_0 := witness.w_41_0
  let w_42_0 := witness.w_42_0
  let w_43_0 := witness.w_43_0
  let w_44_0 := witness.w_44_0
  let w_44_1 := witness.w_44_1
  let w_44_2 := witness.w_44_2
  let w_44_3 := witness.w_44_3
  let w_45_0 := witness.w_45_0
  let w_45_1 := witness.w_45_1
  let w_46_0 := witness.w_46_0
  let w_47_0 := witness.w_47_0
  let w_48_0 : mxxMat2 := MxxRuntime.matrixAdd w_46_0 w_47_0
  let w_49_0 := witness.w_49_0
  let w_50_0 := witness.w_50_0
  let w_51_0 : mxxMat2 := MxxRuntime.matrixAdd w_49_0 w_50_0
  let w_52_0 := witness.w_52_0
  let w_52_1 := witness.w_52_1
  let w_53_0 := witness.w_53_0
  let w_54_0 := witness.w_54_0
  let w_56_0 : Int := ((2 * (Int.fdiv (((((1 + (Int.ofNat i_2)) + (1000 * (Int.fdiv (8800) (1100)))) + ((25 * (Int.fdiv (8800) (1100))) * (Int.fdiv ((Int.fdiv ((Int.ofNat i_1)) (5))) (25)))) + ((Int.fdiv (8800) (1100)) * (Int.fmod ((Int.fdiv ((Int.ofNat i_1)) (5))) (25))))) (8800))) + (2 * (Int.fmod (((((1 + (Int.ofNat i_2)) + (1000 * (Int.fdiv (8800) (1100)))) + ((25 * (Int.fdiv (8800) (1100))) * (Int.fdiv ((Int.fdiv ((Int.ofNat i_1)) (5))) (25)))) + ((Int.fdiv (8800) (1100)) * (Int.fmod ((Int.fdiv ((Int.ofNat i_1)) (5))) (25))))) (8800))))
  let w_57_0 := witness.w_57_0
  let w_59_0 := witness.w_59_0
  let w_60_0 := witness.w_60_0
  let w_61_0 := witness.w_61_0
  let w_62_0 := witness.w_62_0
  let w_62_1 := witness.w_62_1
  let w_63_0 := witness.w_63_0
  let w_64_0 := witness.w_64_0
  let w_65_0 : mxxMat2 := MxxRuntime.matrixAdd w_63_0 w_64_0
  let w_66_0 := witness.w_66_0
  let w_67_0 := witness.w_67_0
  let w_68_0 : mxxMat2 := MxxRuntime.matrixAdd w_66_0 w_67_0
  let w_69_0 := witness.w_69_0
  let w_69_1 := witness.w_69_1
  let w_70_0 := witness.w_70_0
  let w_71_0 := witness.w_71_0
  let w_72_0 := witness.w_72_0
  let w_73_0 := witness.w_73_0
  let w_74_0 := witness.w_74_0
  let w_74_1 := witness.w_74_1
  let w_74_2 := witness.w_74_2
  let w_74_3 := witness.w_74_3
  let w_79_0 := witness.w_79_0
  let w_79_1 := witness.w_79_1
  let w_79_2 := witness.w_79_2
  let w_79_3 := witness.w_79_3
  let w_84_0 := witness.w_84_0
  let w_84_1 := witness.w_84_1
  let w_84_2 := witness.w_84_2
  let w_84_3 := witness.w_84_3
  let w_85_0 : Int := (Int.fmod (((((1 + (Int.ofNat i_2)) + (1000 * (Int.fdiv (8800) (1100)))) + ((25 * (Int.fdiv (8800) (1100))) * (Int.fdiv ((Int.fdiv ((Int.ofNat i_1)) (5))) (25)))) + ((Int.fdiv (8800) (1100)) * (Int.fmod ((Int.fdiv ((Int.ofNat i_1)) (5))) (25))))) (8))
  let w_86_0 : mxxMat1 := MxxRuntime.multiplyMonomial w_84_0 w_85_0
  let w_87_0 : mxxMat1 := MxxRuntime.matrixAdd w_0_0 w_86_0
  let w_89_0 : Int := (Int.fmod (((((1 + (Int.ofNat i_2)) + (1000 * (Int.fdiv (8800) (1100)))) + ((25 * (Int.fdiv (8800) (1100))) * (Int.fdiv ((Int.fdiv ((Int.ofNat i_1)) (5))) (25)))) + ((Int.fdiv (8800) (1100)) * (Int.fmod ((Int.fdiv ((Int.ofNat i_1)) (5))) (25))))) (8))
  let w_90_0 : mxxMat1 := MxxRuntime.multiplyMonomial w_84_1 w_89_0
  let w_91_0 : mxxMat1 := MxxRuntime.matrixAdd w_88_0 w_90_0
  let w_93_0 : Int := (Int.fmod (((((1 + (Int.ofNat i_2)) + (1000 * (Int.fdiv (8800) (1100)))) + ((25 * (Int.fdiv (8800) (1100))) * (Int.fdiv ((Int.fdiv ((Int.ofNat i_1)) (5))) (25)))) + ((Int.fdiv (8800) (1100)) * (Int.fmod ((Int.fdiv ((Int.ofNat i_1)) (5))) (25))))) (8))
  let w_94_0 : mxxMat1 := MxxRuntime.multiplyMonomial w_84_2 w_93_0
  let w_95_0 : mxxMat1 := MxxRuntime.matrixAdd w_92_0 w_94_0
  let w_97_0 : Int := (Int.fmod (((((1 + (Int.ofNat i_2)) + (1000 * (Int.fdiv (8800) (1100)))) + ((25 * (Int.fdiv (8800) (1100))) * (Int.fdiv ((Int.fdiv ((Int.ofNat i_1)) (5))) (25)))) + ((Int.fdiv (8800) (1100)) * (Int.fmod ((Int.fdiv ((Int.ofNat i_1)) (5))) (25))))) (8))
  let w_98_0 : mxxMat1 := MxxRuntime.multiplyMonomial w_84_3 w_97_0
  let w_99_0 : mxxMat1 := MxxRuntime.matrixAdd w_96_0 w_98_0
  scope_1308.constraints_0 w_4_0 w_7_0 w_8_0 ∧
    scope_1308.constraints_1 backend hashModel params i_0 i_1 i_2 w_2_0 w_9_0 w_12_0 w_13_0 w_14_0 w_14_1 w_15_0 w_16_0 w_17_0 w_18_0 w_19_0 w_20_0 w_21_0 w_21_1 w_22_0 w_24_0 ∧
    scope_1308.constraints_2 w_25_0 w_28_0 w_21_1 w_26_0 w_27_0 w_29_0 w_30_0 w_31_0 ∧
    scope_1308.constraints_3 backend hashModel params i_0 i_1 i_2 w_23_0 w_22_0 w_24_0 w_27_0 w_29_0 w_30_0 w_31_0 w_32_0 w_32_1 w_33_0 w_34_0 w_35_0 w_36_0 w_37_0 w_38_0 w_39_0 w_39_1 w_40_0 w_41_0 w_42_0 ∧
    scope_1308.constraints_4 backend hashModel params i_0 i_1 i_2 w_2_0 w_9_0 w_10_0 w_23_0 w_25_0 w_28_0 w_8_0 w_39_1 w_40_0 w_41_0 w_42_0 w_43_0 w_44_0 w_44_1 w_44_2 w_44_3 w_45_0 w_45_1 w_46_0 w_47_0 w_48_0 w_49_0 w_50_0 w_51_0 w_52_0 w_52_1 w_53_0 w_54_0 ∧
    scope_1308.constraints_5 w_55_0 w_58_0 w_52_1 w_56_0 w_57_0 w_59_0 w_60_0 w_61_0 ∧
    scope_1308.constraints_6 backend hashModel params i_0 i_1 i_2 w_23_0 w_53_0 w_54_0 w_57_0 w_59_0 w_60_0 w_61_0 w_62_0 w_62_1 w_63_0 w_64_0 w_65_0 w_66_0 w_67_0 w_68_0 w_69_0 w_69_1 w_70_0 w_71_0 w_72_0 ∧
    scope_1308.constraints_7 backend hashModel params i_0 i_1 i_2 w_2_0 w_4_0 w_5_0 w_23_0 w_55_0 w_58_0 w_75_0 w_76_0 w_77_0 w_78_0 w_80_0 w_81_0 w_82_0 w_83_0 w_1_0 w_3_0 w_44_0 w_44_1 w_44_2 w_44_3 w_69_1 w_70_0 w_71_0 w_72_0 w_73_0 w_74_0 w_74_1 w_74_2 w_74_3 w_79_0 w_79_1 w_79_2 w_79_3 w_84_0 w_84_1 w_84_2 w_84_3 ∧
    scope_1308.constraints_8 w_87_0 w_91_0 w_95_0 w_99_0 outputs

def scope_1308 (backend : MxxRuntime.BackendContext) (hashModel : MxxRuntime.HashModel) (params : Params) (i_0 : Nat) (i_1 : Nat) (i_2 : Nat) (inputs : (scope_1308.InputType)) (outputs : mxxMat1 × mxxMat1 × mxxMat1 × mxxMat1 × Unit) : Prop :=
  ∃ witness : scope_1308.Witness,
    scope_1308.body backend hashModel params i_0 i_1 i_2 inputs outputs witness

abbrev scope_641.constraints_2 (hashModel : MxxRuntime.HashModel) (i_0 : Nat) (w_1_0 : ByteArray) (w_2_0 : Int) (w_0_0 : mxxMat2) (w_23_0 : mxxMat2) (w_24_0 : mxxMat1) (w_26_0 : mxxMat1) (w_28_0 : mxxMat3) (w_29_0 : mxxMat2) (outputs : mxxMat2 × mxxMat2 × Unit) : Prop :=
  (2) ≠ 0 ∧
  MxxRuntime.hashSample (hashModel) ([114, 110, 115, 45, 98, 103, 103, 47, 114, 111, 111, 116, 45, 105, 110, 112, 117, 116, 47, 100, 105, 111, 50, 47, 108, 97, 98, 101, 108, 45, 48]) ([.bytes [109, 101, 109, 98, 101, 114], .integer w_2_0, .bytes [100, 111, 109, 97, 105, 110], .u64Le ((Int.fdiv ((Int.ofNat i_0)) (2))), .bytes [99, 111, 109, 112, 111, 110, 101, 110, 116], .u64Le (2)]) (w_1_0) w_24_0 ∧
  (2) ≠ 0 ∧
  MxxRuntime.hashSample (hashModel) ([114, 110, 115, 45, 98, 103, 103, 47, 114, 111, 111, 116, 45, 105, 110, 112, 117, 116, 47, 100, 105, 111, 50, 47, 108, 97, 98, 101, 108, 45, 48]) ([.bytes [109, 101, 109, 98, 101, 114], .integer w_2_0, .bytes [100, 111, 109, 97, 105, 110], .u64Le ((Int.fdiv ((Int.ofNat i_0)) (2))), .bytes [99, 111, 109, 112, 111, 110, 101, 110, 116], .u64Le (3)]) (w_1_0) w_26_0 ∧
  MxxRuntime.tensorRuns w_0_0 w_28_0 w_29_0 ∧
  outputs = (w_23_0, (w_29_0, ()))

abbrev scope_641.constraints_1 (backend : MxxRuntime.BackendContext) (hashModel : MxxRuntime.HashModel) (i_0 : Nat) (i_2 : Nat) (w_1_0 : ByteArray) (w_2_0 : Int) (w_0_0 : mxxMat2) (w_4_0 : Int) (w_10_0 : mxxMat4) (w_11_0 : mxxMat4) (w_13_0 : mxxMat1) (w_14_0 : mxxMat1) (w_15_0 : mxxMat3) (w_16_0 : mxxMat1) (w_17_0 : mxxMat3) (w_18_0 : mxxMat3) (w_19_0 : mxxMat4) (w_20_0 : mxxMat4) (w_22_0 : mxxMat3) (w_23_0 : mxxMat2) : Prop :=
  MxxRuntime.compactCenteredRebaseRuns 2048 w_10_0 w_11_0 ∧
  (2) ≠ 0 ∧
  MxxRuntime.hashSample (hashModel) ([114, 110, 115, 45, 98, 103, 103, 47, 114, 111, 111, 116, 45, 105, 110, 112, 117, 116, 47, 100, 105, 111, 50, 47, 108, 97, 98, 101, 108, 45, 48]) ([.bytes [109, 101, 109, 98, 101, 114], .integer w_2_0, .bytes [100, 111, 109, 97, 105, 110], .u64Le ((Int.fdiv ((Int.ofNat i_0)) (2))), .bytes [99, 111, 109, 112, 111, 110, 101, 110, 116], .u64Le (1)]) (w_1_0) w_13_0 ∧
  (2) ≠ 0 ∧
  MxxRuntime.hashSample (hashModel) ([114, 110, 115, 45, 98, 103, 103, 47, 114, 111, 111, 116, 45, 105, 110, 112, 117, 116, 47, 100, 105, 111, 50, 47, 111, 110, 101, 45, 112, 114, 105, 118, 97, 116, 101]) ([.bytes [100, 111, 109, 97, 105, 110], .u64Le ((Int.fdiv ((Int.ofNat i_0)) (2))), .bytes [99, 111, 109, 112, 111, 110, 101, 110, 116], .u64Le (2)]) (w_1_0) w_14_0 ∧
  0 ≤ 0 ∧
  0 < 1 ∧
  1 ≤ 1 ∧
  (25) ≠ 0 ∧
  (25) ≠ 0 ∧
  0 ≤ (Int.fmod ((Int.ofNat i_2)) (25)) ∧
  (Int.fmod ((Int.ofNat i_2)) (25)) < (1 + (Int.fmod ((Int.ofNat i_2)) (25))) ∧
  (1 + (Int.fmod ((Int.ofNat i_2)) (25))) ≤ 25 ∧
  MxxRuntime.sliceMatrix w_14_0 0 1 (Int.fmod ((Int.ofNat i_2)) (25)) (1 + (Int.fmod ((Int.ofNat i_2)) (25))) w_15_0 ∧
  (2) ≠ 0 ∧
  MxxRuntime.hashSample (hashModel) ([114, 110, 115, 45, 98, 103, 103, 47, 114, 111, 111, 116, 45, 105, 110, 112, 117, 116, 47, 100, 105, 111, 50, 47, 111, 110, 101, 45, 112, 114, 105, 118, 97, 116, 101]) ([.bytes [100, 111, 109, 97, 105, 110], .u64Le ((Int.fdiv ((Int.ofNat i_0)) (2))), .bytes [99, 111, 109, 112, 111, 110, 101, 110, 116], .u64Le (3)]) (w_1_0) w_16_0 ∧
  0 ≤ 0 ∧
  0 < 1 ∧
  1 ≤ 1 ∧
  (25) ≠ 0 ∧
  (25) ≠ 0 ∧
  0 ≤ (Int.fmod ((Int.ofNat i_2)) (25)) ∧
  (Int.fmod ((Int.ofNat i_2)) (25)) < (1 + (Int.fmod ((Int.ofNat i_2)) (25))) ∧
  (1 + (Int.fmod ((Int.ofNat i_2)) (25))) ≤ 25 ∧
  MxxRuntime.sliceMatrix w_16_0 0 1 (Int.fmod ((Int.ofNat i_2)) (25)) (1 + (Int.fmod ((Int.ofNat i_2)) (25))) w_17_0 ∧
  0 ≤ w_4_0 ∧
  w_4_0 < 2 ∧
  2 = 2 ∧
  MxxRuntime.select w_4_0 [w_15_0, w_17_0] w_18_0 ∧
  MxxRuntime.gadgetDecomposeRuns backend 4096 25 w_18_0 w_19_0 ∧
  MxxRuntime.compactCenteredRebaseRuns 2048 w_19_0 w_20_0 ∧
  MxxRuntime.tensorRuns w_0_0 w_22_0 w_23_0

abbrev scope_641.constraints_0 (backend : MxxRuntime.BackendContext) (hashModel : MxxRuntime.HashModel) (i_0 : Nat) (i_2 : Nat) (w_1_0 : ByteArray) (w_2_0 : Int) (w_3_0 : mxxMat1) (w_4_0 : Int) (w_5_0 : mxxMat1) (w_6_0 : mxxMat3) (w_7_0 : mxxMat1) (w_8_0 : mxxMat3) (w_9_0 : mxxMat3) (w_10_0 : mxxMat4) : Prop :=
  0 ≤ ((Int.ofNat i_2)) ∧
  ((Int.ofNat i_2)) < 50 ∧
  (2) ≠ 0 ∧
  MxxRuntime.hashSample (hashModel) ([114, 110, 115, 45, 98, 103, 103, 47, 114, 111, 111, 116, 45, 105, 110, 112, 117, 116, 47, 100, 105, 111, 50, 47, 108, 97, 98, 101, 108, 45, 48]) ([.bytes [109, 101, 109, 98, 101, 114], .integer w_2_0, .bytes [100, 111, 109, 97, 105, 110], .u64Le ((Int.fdiv ((Int.ofNat i_0)) (2))), .bytes [99, 111, 109, 112, 111, 110, 101, 110, 116], .u64Le (0)]) (w_1_0) w_3_0 ∧
  (25) ≠ 0 ∧
  (2) ≠ 0 ∧
  MxxRuntime.hashSample (hashModel) ([114, 110, 115, 45, 98, 103, 103, 47, 114, 111, 111, 116, 45, 105, 110, 112, 117, 116, 47, 100, 105, 111, 50, 47, 111, 110, 101, 45, 112, 114, 105, 118, 97, 116, 101]) ([.bytes [100, 111, 109, 97, 105, 110], .u64Le ((Int.fdiv ((Int.ofNat i_0)) (2))), .bytes [99, 111, 109, 112, 111, 110, 101, 110, 116], .u64Le (0)]) (w_1_0) w_5_0 ∧
  0 ≤ 0 ∧
  0 < 1 ∧
  1 ≤ 1 ∧
  (25) ≠ 0 ∧
  (25) ≠ 0 ∧
  0 ≤ (Int.fmod ((Int.ofNat i_2)) (25)) ∧
  (Int.fmod ((Int.ofNat i_2)) (25)) < (1 + (Int.fmod ((Int.ofNat i_2)) (25))) ∧
  (1 + (Int.fmod ((Int.ofNat i_2)) (25))) ≤ 25 ∧
  MxxRuntime.sliceMatrix w_5_0 0 1 (Int.fmod ((Int.ofNat i_2)) (25)) (1 + (Int.fmod ((Int.ofNat i_2)) (25))) w_6_0 ∧
  (2) ≠ 0 ∧
  MxxRuntime.hashSample (hashModel) ([114, 110, 115, 45, 98, 103, 103, 47, 114, 111, 111, 116, 45, 105, 110, 112, 117, 116, 47, 100, 105, 111, 50, 47, 111, 110, 101, 45, 112, 114, 105, 118, 97, 116, 101]) ([.bytes [100, 111, 109, 97, 105, 110], .u64Le ((Int.fdiv ((Int.ofNat i_0)) (2))), .bytes [99, 111, 109, 112, 111, 110, 101, 110, 116], .u64Le (1)]) (w_1_0) w_7_0 ∧
  0 ≤ 0 ∧
  0 < 1 ∧
  1 ≤ 1 ∧
  (25) ≠ 0 ∧
  (25) ≠ 0 ∧
  0 ≤ (Int.fmod ((Int.ofNat i_2)) (25)) ∧
  (Int.fmod ((Int.ofNat i_2)) (25)) < (1 + (Int.fmod ((Int.ofNat i_2)) (25))) ∧
  (1 + (Int.fmod ((Int.ofNat i_2)) (25))) ≤ 25 ∧
  MxxRuntime.sliceMatrix w_7_0 0 1 (Int.fmod ((Int.ofNat i_2)) (25)) (1 + (Int.fmod ((Int.ofNat i_2)) (25))) w_8_0 ∧
  0 ≤ w_4_0 ∧
  w_4_0 < 2 ∧
  2 = 2 ∧
  MxxRuntime.select w_4_0 [w_6_0, w_8_0] w_9_0 ∧
  MxxRuntime.gadgetDecomposeRuns backend 4096 25 w_9_0 w_10_0

def scope_641 (backend : MxxRuntime.BackendContext) (hashModel : MxxRuntime.HashModel) (params : Params) (i_0 : Nat) (_ : Nat) (i_2 : Nat) (inputs : ByteArray × Int × Unit) (outputs : mxxMat2 × mxxMat2 × Unit) : Prop :=
  let _params := params
  let _backend := backend
  let w_1_0 : ByteArray := inputs.1
  let w_2_0 : Int := inputs.2.1
  let w_0_0 : mxxMat2 := (MxxRuntime.unitRow ((Int.ofNat i_2)) : mxxMat2)
  ∃ (w_3_0 : mxxMat1),
    let w_4_0 : Int := (Int.fdiv ((Int.ofNat i_2)) (25))
    ∃ (w_5_0 : mxxMat1),
      ∃ (w_6_0 : mxxMat3),
        ∃ (w_7_0 : mxxMat1),
          ∃ (w_8_0 : mxxMat3),
            ∃ (w_9_0 : mxxMat3),
              ∃ (w_10_0 : mxxMat4),
                ∃ (w_11_0 : mxxMat4),
                  let w_12_0 : mxxMat3 := MxxRuntime.matrixMul w_3_0 w_11_0
                  ∃ (w_13_0 : mxxMat1),
                    ∃ (w_14_0 : mxxMat1),
                      ∃ (w_15_0 : mxxMat3),
                        ∃ (w_16_0 : mxxMat1),
                          ∃ (w_17_0 : mxxMat3),
                            ∃ (w_18_0 : mxxMat3),
                              ∃ (w_19_0 : mxxMat4),
                                ∃ (w_20_0 : mxxMat4),
                                  let w_21_0 : mxxMat3 := MxxRuntime.matrixMul w_13_0 w_20_0
                                  let w_22_0 : mxxMat3 := MxxRuntime.matrixAdd w_12_0 w_21_0
                                  ∃ (w_23_0 : mxxMat2),
                                    ∃ (w_24_0 : mxxMat1),
                                      let w_25_0 : mxxMat3 := MxxRuntime.matrixMul w_24_0 w_11_0
                                      ∃ (w_26_0 : mxxMat1),
                                        let w_27_0 : mxxMat3 := MxxRuntime.matrixMul w_26_0 w_20_0
                                        let w_28_0 : mxxMat3 := MxxRuntime.matrixAdd w_25_0 w_27_0
                                        ∃ (w_29_0 : mxxMat2),
                                          scope_641.constraints_0 backend hashModel i_0 i_2 w_1_0 w_2_0 w_3_0 w_4_0 w_5_0 w_6_0 w_7_0 w_8_0 w_9_0 w_10_0 ∧
    scope_641.constraints_1 backend hashModel i_0 i_2 w_1_0 w_2_0 w_0_0 w_4_0 w_10_0 w_11_0 w_13_0 w_14_0 w_15_0 w_16_0 w_17_0 w_18_0 w_19_0 w_20_0 w_22_0 w_23_0 ∧
    scope_641.constraints_2 hashModel i_0 w_1_0 w_2_0 w_0_0 w_23_0 w_24_0 w_26_0 w_28_0 w_29_0 outputs

abbrev scope_1309.constraints_0 (w_1_0 : Fin 50 → mxxMat2) (w_8_0 : Fin 50 → mxxMat2) (w_4_0 : Int) (w_5_0 : mxxMat2) (w_6_0 : mxxMat2) (w_9_0 : mxxMat2) (w_10_0 : mxxMat2) (outputs : mxxMat2 × mxxMat2 × Unit) : Prop :=
  0 ≤ w_4_0 ∧
  w_4_0 < 50 ∧
  MxxRuntime.familyGetDynamic w_1_0 w_4_0 w_5_0 ∧
  0 ≤ w_4_0 ∧
  w_4_0 < 50 ∧
  MxxRuntime.familyGetDynamic w_8_0 w_4_0 w_9_0 ∧
  outputs = (w_6_0, (w_10_0, ()))

def scope_1309 (backend : MxxRuntime.BackendContext) (_ : MxxRuntime.HashModel) (params : Params) (_ : Nat) (_ : Nat) (i_2 : Nat) (inputs : mxxMat2 × mxxMat2 × (Fin 50 → mxxMat2) × (Fin 50 → mxxMat2) × Unit) (outputs : mxxMat2 × mxxMat2 × Unit) : Prop :=
  let _params := params
  let _backend := backend
  let w_0_0 : mxxMat2 := inputs.1
  let w_7_0 : mxxMat2 := inputs.2.1
  let w_1_0 : Fin 50 → mxxMat2 := inputs.2.2.1
  let w_8_0 : Fin 50 → mxxMat2 := inputs.2.2.2.1
  let w_2_0 : Int := (Int.ofNat i_2)
  let w_3_0 : Int := 2
  let w_4_0 : Int := (w_2_0 + w_3_0)
  ∃ (w_5_0 : mxxMat2),
    let w_6_0 : mxxMat2 := MxxRuntime.matrixAdd w_0_0 w_5_0
    ∃ (w_9_0 : mxxMat2),
      let w_10_0 : mxxMat2 := MxxRuntime.matrixAdd w_7_0 w_9_0
      scope_1309.constraints_0 w_1_0 w_8_0 w_4_0 w_5_0 w_6_0 w_9_0 w_10_0 outputs

abbrev scope_642.constraints_3 (w_0_0 : mxxMat2) (w_18_0 : mxxMat4) (w_19_0 : mxxMat4) (w_21_0 : mxxMat3) (w_22_0 : mxxMat2) (w_27_0 : mxxMat3) (w_28_0 : mxxMat2) (outputs : mxxMat2 × mxxMat2 × Unit) : Prop :=
  MxxRuntime.compactCenteredRebaseRuns 2048 w_18_0 w_19_0 ∧
  MxxRuntime.tensorRuns w_0_0 w_21_0 w_22_0 ∧
  MxxRuntime.tensorRuns w_0_0 w_27_0 w_28_0 ∧
  outputs = (w_22_0, (w_28_0, ()))

abbrev scope_642.constraints_2 (backend : MxxRuntime.BackendContext) (i_2 : Nat) (w_13_0 : mxxMat1) (w_15_0 : mxxMat1) (w_2_0 : Int) (w_5_0 : mxxMat3) (w_6_0 : mxxMat1) (w_7_0 : mxxMat3) (w_8_0 : mxxMat3) (w_9_0 : mxxMat4) (w_10_0 : mxxMat4) (w_14_0 : mxxMat3) (w_16_0 : mxxMat3) (w_17_0 : mxxMat3) (w_18_0 : mxxMat4) : Prop :=
  (Int.fmod ((Int.ofNat i_2)) (25)) < (1 + (Int.fmod ((Int.ofNat i_2)) (25))) ∧
  (1 + (Int.fmod ((Int.ofNat i_2)) (25))) ≤ 25 ∧
  MxxRuntime.sliceMatrix w_6_0 0 1 (Int.fmod ((Int.ofNat i_2)) (25)) (1 + (Int.fmod ((Int.ofNat i_2)) (25))) w_7_0 ∧
  0 ≤ w_2_0 ∧
  w_2_0 < 2 ∧
  2 = 2 ∧
  MxxRuntime.select w_2_0 [w_5_0, w_7_0] w_8_0 ∧
  MxxRuntime.gadgetDecomposeRuns backend 4096 25 w_8_0 w_9_0 ∧
  MxxRuntime.compactCenteredRebaseRuns 2048 w_9_0 w_10_0 ∧
  0 ≤ 0 ∧
  0 < 1 ∧
  1 ≤ 1 ∧
  (25) ≠ 0 ∧
  (25) ≠ 0 ∧
  0 ≤ (Int.fmod ((Int.ofNat i_2)) (25)) ∧
  (Int.fmod ((Int.ofNat i_2)) (25)) < (1 + (Int.fmod ((Int.ofNat i_2)) (25))) ∧
  (1 + (Int.fmod ((Int.ofNat i_2)) (25))) ≤ 25 ∧
  MxxRuntime.sliceMatrix w_13_0 0 1 (Int.fmod ((Int.ofNat i_2)) (25)) (1 + (Int.fmod ((Int.ofNat i_2)) (25))) w_14_0 ∧
  0 ≤ 0 ∧
  0 < 1 ∧
  1 ≤ 1 ∧
  (25) ≠ 0 ∧
  (25) ≠ 0 ∧
  0 ≤ (Int.fmod ((Int.ofNat i_2)) (25)) ∧
  (Int.fmod ((Int.ofNat i_2)) (25)) < (1 + (Int.fmod ((Int.ofNat i_2)) (25))) ∧
  (1 + (Int.fmod ((Int.ofNat i_2)) (25))) ≤ 25 ∧
  MxxRuntime.sliceMatrix w_15_0 0 1 (Int.fmod ((Int.ofNat i_2)) (25)) (1 + (Int.fmod ((Int.ofNat i_2)) (25))) w_16_0 ∧
  0 ≤ w_2_0 ∧
  w_2_0 < 2 ∧
  2 = 2 ∧
  MxxRuntime.select w_2_0 [w_14_0, w_16_0] w_17_0 ∧
  MxxRuntime.gadgetDecomposeRuns backend 4096 25 w_17_0 w_18_0

abbrev scope_642.constraints_1 (hashModel : MxxRuntime.HashModel) (i_0 : Nat) (i_1 : Nat) (i_2 : Nat) (w_3_0 : ByteArray) (w_4_0 : mxxMat1) (w_5_0 : mxxMat3) (w_6_0 : mxxMat1) : Prop :=
  (Int.fmod ((Int.ofNat i_2)) (25)) < (1 + (Int.fmod ((Int.ofNat i_2)) (25))) ∧
  (1 + (Int.fmod ((Int.ofNat i_2)) (25))) ≤ 25 ∧
  MxxRuntime.sliceMatrix w_4_0 0 1 (Int.fmod ((Int.ofNat i_2)) (25)) (1 + (Int.fmod ((Int.ofNat i_2)) (25))) w_5_0 ∧
  (5500) ≠ 0 ∧
  (5500) ≠ 0 ∧
  (5) ≠ 0 ∧
  (25) ≠ 0 ∧
  (5500) ≠ 0 ∧
  (5) ≠ 0 ∧
  (5500) ≠ 0 ∧
  (5) ≠ 0 ∧
  (25) ≠ 0 ∧
  (44000) ≠ 0 ∧
  (5500) ≠ 0 ∧
  (5500) ≠ 0 ∧
  (5) ≠ 0 ∧
  (25) ≠ 0 ∧
  (5500) ≠ 0 ∧
  (5) ≠ 0 ∧
  (5500) ≠ 0 ∧
  (5) ≠ 0 ∧
  (25) ≠ 0 ∧
  (44000) ≠ 0 ∧
  (2) ≠ 0 ∧
  (2) ≠ 0 ∧
  MxxRuntime.hashSample (hashModel) ([114, 110, 115, 45, 98, 103, 103, 47, 114, 104, 115, 47, 82, 104, 115, 73, 100, 40, 53, 41, 47, 48, 47, 49]) ([.bytes [112, 97, 114, 97, 109, 101, 116, 101, 114, 115], .decimal (mxxNat4), .bytes [112, 114, 111, 103, 114, 97, 109], .decimal (mxxNat6), .bytes [109, 101, 109, 98, 101, 114], .integer (((2 * (Int.fdiv (((((5000 * (Int.fdiv (44000) (5500))) + ((125 * (Int.fdiv (44000) (5500))) * (Int.fdiv ((Int.fdiv ((Int.ofNat i_1)) (5))) (25)))) + ((25 * (Int.fdiv (44000) (5500))) * (Int.fmod ((Int.ofNat i_1)) (5)))) + ((Int.fdiv (44000) (5500)) * (Int.fmod ((Int.fdiv ((Int.ofNat i_1)) (5))) (25))))) (44000))) + (2 * (Int.fmod (((((5000 * (Int.fdiv (44000) (5500))) + ((125 * (Int.fdiv (44000) (5500))) * (Int.fdiv ((Int.fdiv ((Int.ofNat i_1)) (5))) (25)))) + ((25 * (Int.fdiv (44000) (5500))) * (Int.fmod ((Int.ofNat i_1)) (5)))) + ((Int.fdiv (44000) (5500)) * (Int.fmod ((Int.fdiv ((Int.ofNat i_1)) (5))) (25))))) (44000))))), .bytes [100, 111, 109, 97, 105, 110], .u64Le ((Int.fdiv ((Int.ofNat i_0)) (2))), .u64Le ((Int.fmod ((Int.ofNat i_0)) (2))), .bytes [99, 111, 109, 112, 111, 110, 101, 110, 116], .u64Le (1)]) (w_3_0) w_6_0 ∧
  0 ≤ 0 ∧
  0 < 1 ∧
  1 ≤ 1 ∧
  (25) ≠ 0 ∧
  (25) ≠ 0 ∧
  0 ≤ (Int.fmod ((Int.ofNat i_2)) (25))

abbrev scope_642.constraints_0 (hashModel : MxxRuntime.HashModel) (i_0 : Nat) (i_1 : Nat) (i_2 : Nat) (w_3_0 : ByteArray) (w_4_0 : mxxMat1) : Prop :=
  0 ≤ ((Int.ofNat i_2)) ∧
  ((Int.ofNat i_2)) < 50 ∧
  (25) ≠ 0 ∧
  (5500) ≠ 0 ∧
  (5500) ≠ 0 ∧
  (5) ≠ 0 ∧
  (25) ≠ 0 ∧
  (5500) ≠ 0 ∧
  (5) ≠ 0 ∧
  (5500) ≠ 0 ∧
  (5) ≠ 0 ∧
  (25) ≠ 0 ∧
  (44000) ≠ 0 ∧
  (5500) ≠ 0 ∧
  (5500) ≠ 0 ∧
  (5) ≠ 0 ∧
  (25) ≠ 0 ∧
  (5500) ≠ 0 ∧
  (5) ≠ 0 ∧
  (5500) ≠ 0 ∧
  (5) ≠ 0 ∧
  (25) ≠ 0 ∧
  (44000) ≠ 0 ∧
  (2) ≠ 0 ∧
  (2) ≠ 0 ∧
  MxxRuntime.hashSample (hashModel) ([114, 110, 115, 45, 98, 103, 103, 47, 114, 104, 115, 47, 82, 104, 115, 73, 100, 40, 53, 41, 47, 48, 47, 49]) ([.bytes [112, 97, 114, 97, 109, 101, 116, 101, 114, 115], .decimal (mxxNat4), .bytes [112, 114, 111, 103, 114, 97, 109], .decimal (mxxNat6), .bytes [109, 101, 109, 98, 101, 114], .integer (((2 * (Int.fdiv (((((5000 * (Int.fdiv (44000) (5500))) + ((125 * (Int.fdiv (44000) (5500))) * (Int.fdiv ((Int.fdiv ((Int.ofNat i_1)) (5))) (25)))) + ((25 * (Int.fdiv (44000) (5500))) * (Int.fmod ((Int.ofNat i_1)) (5)))) + ((Int.fdiv (44000) (5500)) * (Int.fmod ((Int.fdiv ((Int.ofNat i_1)) (5))) (25))))) (44000))) + (2 * (Int.fmod (((((5000 * (Int.fdiv (44000) (5500))) + ((125 * (Int.fdiv (44000) (5500))) * (Int.fdiv ((Int.fdiv ((Int.ofNat i_1)) (5))) (25)))) + ((25 * (Int.fdiv (44000) (5500))) * (Int.fmod ((Int.ofNat i_1)) (5)))) + ((Int.fdiv (44000) (5500)) * (Int.fmod ((Int.fdiv ((Int.ofNat i_1)) (5))) (25))))) (44000))))), .bytes [100, 111, 109, 97, 105, 110], .u64Le ((Int.fdiv ((Int.ofNat i_0)) (2))), .u64Le ((Int.fmod ((Int.ofNat i_0)) (2))), .bytes [99, 111, 109, 112, 111, 110, 101, 110, 116], .u64Le (0)]) (w_3_0) w_4_0 ∧
  0 ≤ 0 ∧
  0 < 1 ∧
  1 ≤ 1 ∧
  (25) ≠ 0 ∧
  (25) ≠ 0 ∧
  0 ≤ (Int.fmod ((Int.ofNat i_2)) (25))

def scope_642 (backend : MxxRuntime.BackendContext) (hashModel : MxxRuntime.HashModel) (params : Params) (i_0 : Nat) (i_1 : Nat) (i_2 : Nat) (inputs : mxxMat1 × ByteArray × mxxMat1 × mxxMat1 × mxxMat1 × mxxMat1 × mxxMat1 × Unit) (outputs : mxxMat2 × mxxMat2 × Unit) : Prop :=
  let _params := params
  let _backend := backend
  let w_1_0 : mxxMat1 := inputs.1
  let w_3_0 : ByteArray := inputs.2.1
  let w_12_0 : mxxMat1 := inputs.2.2.1
  let w_13_0 : mxxMat1 := inputs.2.2.2.1
  let w_15_0 : mxxMat1 := inputs.2.2.2.2.1
  let w_23_0 : mxxMat1 := inputs.2.2.2.2.2.1
  let w_25_0 : mxxMat1 := inputs.2.2.2.2.2.2.1
  let w_0_0 : mxxMat2 := (MxxRuntime.unitRow ((Int.ofNat i_2)) : mxxMat2)
  let w_2_0 : Int := (Int.fdiv ((Int.ofNat i_2)) (25))
  ∃ (w_4_0 : mxxMat1),
    ∃ (w_5_0 : mxxMat3),
      ∃ (w_6_0 : mxxMat1),
        ∃ (w_7_0 : mxxMat3),
          ∃ (w_8_0 : mxxMat3),
            ∃ (w_9_0 : mxxMat4),
              ∃ (w_10_0 : mxxMat4),
                let w_11_0 : mxxMat3 := MxxRuntime.matrixMul w_1_0 w_10_0
                ∃ (w_14_0 : mxxMat3),
                  ∃ (w_16_0 : mxxMat3),
                    ∃ (w_17_0 : mxxMat3),
                      ∃ (w_18_0 : mxxMat4),
                        ∃ (w_19_0 : mxxMat4),
                          let w_20_0 : mxxMat3 := MxxRuntime.matrixMul w_12_0 w_19_0
                          let w_21_0 : mxxMat3 := MxxRuntime.matrixAdd w_11_0 w_20_0
                          ∃ (w_22_0 : mxxMat2),
                            let w_24_0 : mxxMat3 := MxxRuntime.matrixMul w_23_0 w_10_0
                            let w_26_0 : mxxMat3 := MxxRuntime.matrixMul w_25_0 w_19_0
                            let w_27_0 : mxxMat3 := MxxRuntime.matrixAdd w_24_0 w_26_0
                            ∃ (w_28_0 : mxxMat2),
                              scope_642.constraints_0 hashModel i_0 i_1 i_2 w_3_0 w_4_0 ∧
    scope_642.constraints_1 hashModel i_0 i_1 i_2 w_3_0 w_4_0 w_5_0 w_6_0 ∧
    scope_642.constraints_2 backend i_2 w_13_0 w_15_0 w_2_0 w_5_0 w_6_0 w_7_0 w_8_0 w_9_0 w_10_0 w_14_0 w_16_0 w_17_0 w_18_0 ∧
    scope_642.constraints_3 w_0_0 w_18_0 w_19_0 w_21_0 w_22_0 w_27_0 w_28_0 outputs

abbrev scope_1310.constraints_0 (w_1_0 : Fin 50 → mxxMat2) (w_8_0 : Fin 50 → mxxMat2) (w_4_0 : Int) (w_5_0 : mxxMat2) (w_6_0 : mxxMat2) (w_9_0 : mxxMat2) (w_10_0 : mxxMat2) (outputs : mxxMat2 × mxxMat2 × Unit) : Prop :=
  0 ≤ w_4_0 ∧
  w_4_0 < 50 ∧
  MxxRuntime.familyGetDynamic w_1_0 w_4_0 w_5_0 ∧
  0 ≤ w_4_0 ∧
  w_4_0 < 50 ∧
  MxxRuntime.familyGetDynamic w_8_0 w_4_0 w_9_0 ∧
  outputs = (w_6_0, (w_10_0, ()))

def scope_1310 (backend : MxxRuntime.BackendContext) (_ : MxxRuntime.HashModel) (params : Params) (_ : Nat) (_ : Nat) (i_2 : Nat) (inputs : mxxMat2 × mxxMat2 × (Fin 50 → mxxMat2) × (Fin 50 → mxxMat2) × Unit) (outputs : mxxMat2 × mxxMat2 × Unit) : Prop :=
  let _params := params
  let _backend := backend
  let w_0_0 : mxxMat2 := inputs.1
  let w_7_0 : mxxMat2 := inputs.2.1
  let w_1_0 : Fin 50 → mxxMat2 := inputs.2.2.1
  let w_8_0 : Fin 50 → mxxMat2 := inputs.2.2.2.1
  let w_2_0 : Int := (Int.ofNat i_2)
  let w_3_0 : Int := 2
  let w_4_0 : Int := (w_2_0 + w_3_0)
  ∃ (w_5_0 : mxxMat2),
    let w_6_0 : mxxMat2 := MxxRuntime.matrixAdd w_0_0 w_5_0
    ∃ (w_9_0 : mxxMat2),
      let w_10_0 : mxxMat2 := MxxRuntime.matrixAdd w_7_0 w_9_0
      scope_1310.constraints_0 w_1_0 w_8_0 w_4_0 w_5_0 w_6_0 w_9_0 w_10_0 outputs

abbrev scope_817.constraints_2 (hashModel : MxxRuntime.HashModel) (i_0 : Nat) (w_1_0 : ByteArray) (w_2_0 : Int) (w_0_0 : mxxMat2) (w_23_0 : mxxMat2) (w_24_0 : mxxMat1) (w_26_0 : mxxMat1) (w_28_0 : mxxMat3) (w_29_0 : mxxMat2) (outputs : mxxMat2 × mxxMat2 × Unit) : Prop :=
  (2) ≠ 0 ∧
  MxxRuntime.hashSample (hashModel) ([114, 110, 115, 45, 98, 103, 103, 47, 114, 111, 111, 116, 45, 105, 110, 112, 117, 116, 47, 100, 105, 111, 50, 47, 108, 97, 98, 101, 108, 45, 48]) ([.bytes [109, 101, 109, 98, 101, 114], .integer w_2_0, .bytes [100, 111, 109, 97, 105, 110], .u64Le ((Int.fdiv ((Int.ofNat i_0)) (2))), .bytes [99, 111, 109, 112, 111, 110, 101, 110, 116], .u64Le (2)]) (w_1_0) w_24_0 ∧
  (2) ≠ 0 ∧
  MxxRuntime.hashSample (hashModel) ([114, 110, 115, 45, 98, 103, 103, 47, 114, 111, 111, 116, 45, 105, 110, 112, 117, 116, 47, 100, 105, 111, 50, 47, 108, 97, 98, 101, 108, 45, 48]) ([.bytes [109, 101, 109, 98, 101, 114], .integer w_2_0, .bytes [100, 111, 109, 97, 105, 110], .u64Le ((Int.fdiv ((Int.ofNat i_0)) (2))), .bytes [99, 111, 109, 112, 111, 110, 101, 110, 116], .u64Le (3)]) (w_1_0) w_26_0 ∧
  MxxRuntime.tensorRuns w_0_0 w_28_0 w_29_0 ∧
  outputs = (w_23_0, (w_29_0, ()))

abbrev scope_817.constraints_1 (backend : MxxRuntime.BackendContext) (hashModel : MxxRuntime.HashModel) (i_0 : Nat) (i_3 : Nat) (w_1_0 : ByteArray) (w_2_0 : Int) (w_0_0 : mxxMat2) (w_4_0 : Int) (w_10_0 : mxxMat4) (w_11_0 : mxxMat4) (w_13_0 : mxxMat1) (w_14_0 : mxxMat1) (w_15_0 : mxxMat3) (w_16_0 : mxxMat1) (w_17_0 : mxxMat3) (w_18_0 : mxxMat3) (w_19_0 : mxxMat4) (w_20_0 : mxxMat4) (w_22_0 : mxxMat3) (w_23_0 : mxxMat2) : Prop :=
  MxxRuntime.compactCenteredRebaseRuns 2048 w_10_0 w_11_0 ∧
  (2) ≠ 0 ∧
  MxxRuntime.hashSample (hashModel) ([114, 110, 115, 45, 98, 103, 103, 47, 114, 111, 111, 116, 45, 105, 110, 112, 117, 116, 47, 100, 105, 111, 50, 47, 108, 97, 98, 101, 108, 45, 48]) ([.bytes [109, 101, 109, 98, 101, 114], .integer w_2_0, .bytes [100, 111, 109, 97, 105, 110], .u64Le ((Int.fdiv ((Int.ofNat i_0)) (2))), .bytes [99, 111, 109, 112, 111, 110, 101, 110, 116], .u64Le (1)]) (w_1_0) w_13_0 ∧
  (2) ≠ 0 ∧
  MxxRuntime.hashSample (hashModel) ([114, 110, 115, 45, 98, 103, 103, 47, 114, 111, 111, 116, 45, 105, 110, 112, 117, 116, 47, 100, 105, 111, 50, 47, 111, 110, 101, 45, 112, 114, 105, 118, 97, 116, 101]) ([.bytes [100, 111, 109, 97, 105, 110], .u64Le ((Int.fdiv ((Int.ofNat i_0)) (2))), .bytes [99, 111, 109, 112, 111, 110, 101, 110, 116], .u64Le (2)]) (w_1_0) w_14_0 ∧
  0 ≤ 0 ∧
  0 < 1 ∧
  1 ≤ 1 ∧
  (25) ≠ 0 ∧
  (25) ≠ 0 ∧
  0 ≤ (Int.fmod ((Int.ofNat i_3)) (25)) ∧
  (Int.fmod ((Int.ofNat i_3)) (25)) < (1 + (Int.fmod ((Int.ofNat i_3)) (25))) ∧
  (1 + (Int.fmod ((Int.ofNat i_3)) (25))) ≤ 25 ∧
  MxxRuntime.sliceMatrix w_14_0 0 1 (Int.fmod ((Int.ofNat i_3)) (25)) (1 + (Int.fmod ((Int.ofNat i_3)) (25))) w_15_0 ∧
  (2) ≠ 0 ∧
  MxxRuntime.hashSample (hashModel) ([114, 110, 115, 45, 98, 103, 103, 47, 114, 111, 111, 116, 45, 105, 110, 112, 117, 116, 47, 100, 105, 111, 50, 47, 111, 110, 101, 45, 112, 114, 105, 118, 97, 116, 101]) ([.bytes [100, 111, 109, 97, 105, 110], .u64Le ((Int.fdiv ((Int.ofNat i_0)) (2))), .bytes [99, 111, 109, 112, 111, 110, 101, 110, 116], .u64Le (3)]) (w_1_0) w_16_0 ∧
  0 ≤ 0 ∧
  0 < 1 ∧
  1 ≤ 1 ∧
  (25) ≠ 0 ∧
  (25) ≠ 0 ∧
  0 ≤ (Int.fmod ((Int.ofNat i_3)) (25)) ∧
  (Int.fmod ((Int.ofNat i_3)) (25)) < (1 + (Int.fmod ((Int.ofNat i_3)) (25))) ∧
  (1 + (Int.fmod ((Int.ofNat i_3)) (25))) ≤ 25 ∧
  MxxRuntime.sliceMatrix w_16_0 0 1 (Int.fmod ((Int.ofNat i_3)) (25)) (1 + (Int.fmod ((Int.ofNat i_3)) (25))) w_17_0 ∧
  0 ≤ w_4_0 ∧
  w_4_0 < 2 ∧
  2 = 2 ∧
  MxxRuntime.select w_4_0 [w_15_0, w_17_0] w_18_0 ∧
  MxxRuntime.gadgetDecomposeRuns backend 4096 25 w_18_0 w_19_0 ∧
  MxxRuntime.compactCenteredRebaseRuns 2048 w_19_0 w_20_0 ∧
  MxxRuntime.tensorRuns w_0_0 w_22_0 w_23_0

abbrev scope_817.constraints_0 (backend : MxxRuntime.BackendContext) (hashModel : MxxRuntime.HashModel) (i_0 : Nat) (i_3 : Nat) (w_1_0 : ByteArray) (w_2_0 : Int) (w_3_0 : mxxMat1) (w_4_0 : Int) (w_5_0 : mxxMat1) (w_6_0 : mxxMat3) (w_7_0 : mxxMat1) (w_8_0 : mxxMat3) (w_9_0 : mxxMat3) (w_10_0 : mxxMat4) : Prop :=
  0 ≤ ((Int.ofNat i_3)) ∧
  ((Int.ofNat i_3)) < 50 ∧
  (2) ≠ 0 ∧
  MxxRuntime.hashSample (hashModel) ([114, 110, 115, 45, 98, 103, 103, 47, 114, 111, 111, 116, 45, 105, 110, 112, 117, 116, 47, 100, 105, 111, 50, 47, 108, 97, 98, 101, 108, 45, 48]) ([.bytes [109, 101, 109, 98, 101, 114], .integer w_2_0, .bytes [100, 111, 109, 97, 105, 110], .u64Le ((Int.fdiv ((Int.ofNat i_0)) (2))), .bytes [99, 111, 109, 112, 111, 110, 101, 110, 116], .u64Le (0)]) (w_1_0) w_3_0 ∧
  (25) ≠ 0 ∧
  (2) ≠ 0 ∧
  MxxRuntime.hashSample (hashModel) ([114, 110, 115, 45, 98, 103, 103, 47, 114, 111, 111, 116, 45, 105, 110, 112, 117, 116, 47, 100, 105, 111, 50, 47, 111, 110, 101, 45, 112, 114, 105, 118, 97, 116, 101]) ([.bytes [100, 111, 109, 97, 105, 110], .u64Le ((Int.fdiv ((Int.ofNat i_0)) (2))), .bytes [99, 111, 109, 112, 111, 110, 101, 110, 116], .u64Le (0)]) (w_1_0) w_5_0 ∧
  0 ≤ 0 ∧
  0 < 1 ∧
  1 ≤ 1 ∧
  (25) ≠ 0 ∧
  (25) ≠ 0 ∧
  0 ≤ (Int.fmod ((Int.ofNat i_3)) (25)) ∧
  (Int.fmod ((Int.ofNat i_3)) (25)) < (1 + (Int.fmod ((Int.ofNat i_3)) (25))) ∧
  (1 + (Int.fmod ((Int.ofNat i_3)) (25))) ≤ 25 ∧
  MxxRuntime.sliceMatrix w_5_0 0 1 (Int.fmod ((Int.ofNat i_3)) (25)) (1 + (Int.fmod ((Int.ofNat i_3)) (25))) w_6_0 ∧
  (2) ≠ 0 ∧
  MxxRuntime.hashSample (hashModel) ([114, 110, 115, 45, 98, 103, 103, 47, 114, 111, 111, 116, 45, 105, 110, 112, 117, 116, 47, 100, 105, 111, 50, 47, 111, 110, 101, 45, 112, 114, 105, 118, 97, 116, 101]) ([.bytes [100, 111, 109, 97, 105, 110], .u64Le ((Int.fdiv ((Int.ofNat i_0)) (2))), .bytes [99, 111, 109, 112, 111, 110, 101, 110, 116], .u64Le (1)]) (w_1_0) w_7_0 ∧
  0 ≤ 0 ∧
  0 < 1 ∧
  1 ≤ 1 ∧
  (25) ≠ 0 ∧
  (25) ≠ 0 ∧
  0 ≤ (Int.fmod ((Int.ofNat i_3)) (25)) ∧
  (Int.fmod ((Int.ofNat i_3)) (25)) < (1 + (Int.fmod ((Int.ofNat i_3)) (25))) ∧
  (1 + (Int.fmod ((Int.ofNat i_3)) (25))) ≤ 25 ∧
  MxxRuntime.sliceMatrix w_7_0 0 1 (Int.fmod ((Int.ofNat i_3)) (25)) (1 + (Int.fmod ((Int.ofNat i_3)) (25))) w_8_0 ∧
  0 ≤ w_4_0 ∧
  w_4_0 < 2 ∧
  2 = 2 ∧
  MxxRuntime.select w_4_0 [w_6_0, w_8_0] w_9_0 ∧
  MxxRuntime.gadgetDecomposeRuns backend 4096 25 w_9_0 w_10_0

def scope_817 (backend : MxxRuntime.BackendContext) (hashModel : MxxRuntime.HashModel) (params : Params) (i_0 : Nat) (_ : Nat) (_ : Nat) (i_3 : Nat) (inputs : ByteArray × Int × Unit) (outputs : mxxMat2 × mxxMat2 × Unit) : Prop :=
  let _params := params
  let _backend := backend
  let w_1_0 : ByteArray := inputs.1
  let w_2_0 : Int := inputs.2.1
  let w_0_0 : mxxMat2 := (MxxRuntime.unitRow ((Int.ofNat i_3)) : mxxMat2)
  ∃ (w_3_0 : mxxMat1),
    let w_4_0 : Int := (Int.fdiv ((Int.ofNat i_3)) (25))
    ∃ (w_5_0 : mxxMat1),
      ∃ (w_6_0 : mxxMat3),
        ∃ (w_7_0 : mxxMat1),
          ∃ (w_8_0 : mxxMat3),
            ∃ (w_9_0 : mxxMat3),
              ∃ (w_10_0 : mxxMat4),
                ∃ (w_11_0 : mxxMat4),
                  let w_12_0 : mxxMat3 := MxxRuntime.matrixMul w_3_0 w_11_0
                  ∃ (w_13_0 : mxxMat1),
                    ∃ (w_14_0 : mxxMat1),
                      ∃ (w_15_0 : mxxMat3),
                        ∃ (w_16_0 : mxxMat1),
                          ∃ (w_17_0 : mxxMat3),
                            ∃ (w_18_0 : mxxMat3),
                              ∃ (w_19_0 : mxxMat4),
                                ∃ (w_20_0 : mxxMat4),
                                  let w_21_0 : mxxMat3 := MxxRuntime.matrixMul w_13_0 w_20_0
                                  let w_22_0 : mxxMat3 := MxxRuntime.matrixAdd w_12_0 w_21_0
                                  ∃ (w_23_0 : mxxMat2),
                                    ∃ (w_24_0 : mxxMat1),
                                      let w_25_0 : mxxMat3 := MxxRuntime.matrixMul w_24_0 w_11_0
                                      ∃ (w_26_0 : mxxMat1),
                                        let w_27_0 : mxxMat3 := MxxRuntime.matrixMul w_26_0 w_20_0
                                        let w_28_0 : mxxMat3 := MxxRuntime.matrixAdd w_25_0 w_27_0
                                        ∃ (w_29_0 : mxxMat2),
                                          scope_817.constraints_0 backend hashModel i_0 i_3 w_1_0 w_2_0 w_3_0 w_4_0 w_5_0 w_6_0 w_7_0 w_8_0 w_9_0 w_10_0 ∧
    scope_817.constraints_1 backend hashModel i_0 i_3 w_1_0 w_2_0 w_0_0 w_4_0 w_10_0 w_11_0 w_13_0 w_14_0 w_15_0 w_16_0 w_17_0 w_18_0 w_19_0 w_20_0 w_22_0 w_23_0 ∧
    scope_817.constraints_2 hashModel i_0 w_1_0 w_2_0 w_0_0 w_23_0 w_24_0 w_26_0 w_28_0 w_29_0 outputs

abbrev scope_1542.constraints_0 (w_1_0 : Fin 50 → mxxMat2) (w_8_0 : Fin 50 → mxxMat2) (w_4_0 : Int) (w_5_0 : mxxMat2) (w_6_0 : mxxMat2) (w_9_0 : mxxMat2) (w_10_0 : mxxMat2) (outputs : mxxMat2 × mxxMat2 × Unit) : Prop :=
  0 ≤ w_4_0 ∧
  w_4_0 < 50 ∧
  MxxRuntime.familyGetDynamic w_1_0 w_4_0 w_5_0 ∧
  0 ≤ w_4_0 ∧
  w_4_0 < 50 ∧
  MxxRuntime.familyGetDynamic w_8_0 w_4_0 w_9_0 ∧
  outputs = (w_6_0, (w_10_0, ()))

def scope_1542 (backend : MxxRuntime.BackendContext) (_ : MxxRuntime.HashModel) (params : Params) (_ : Nat) (_ : Nat) (_ : Nat) (i_3 : Nat) (inputs : mxxMat2 × mxxMat2 × (Fin 50 → mxxMat2) × (Fin 50 → mxxMat2) × Unit) (outputs : mxxMat2 × mxxMat2 × Unit) : Prop :=
  let _params := params
  let _backend := backend
  let w_0_0 : mxxMat2 := inputs.1
  let w_7_0 : mxxMat2 := inputs.2.1
  let w_1_0 : Fin 50 → mxxMat2 := inputs.2.2.1
  let w_8_0 : Fin 50 → mxxMat2 := inputs.2.2.2.1
  let w_2_0 : Int := (Int.ofNat i_3)
  let w_3_0 : Int := 2
  let w_4_0 : Int := (w_2_0 + w_3_0)
  ∃ (w_5_0 : mxxMat2),
    let w_6_0 : mxxMat2 := MxxRuntime.matrixAdd w_0_0 w_5_0
    ∃ (w_9_0 : mxxMat2),
      let w_10_0 : mxxMat2 := MxxRuntime.matrixAdd w_7_0 w_9_0
      scope_1542.constraints_0 w_1_0 w_8_0 w_4_0 w_5_0 w_6_0 w_9_0 w_10_0 outputs

abbrev scope_818.constraints_3 (w_0_0 : mxxMat2) (w_18_0 : mxxMat4) (w_19_0 : mxxMat4) (w_21_0 : mxxMat3) (w_22_0 : mxxMat2) (w_27_0 : mxxMat3) (w_28_0 : mxxMat2) (outputs : mxxMat2 × mxxMat2 × Unit) : Prop :=
  MxxRuntime.compactCenteredRebaseRuns 2048 w_18_0 w_19_0 ∧
  MxxRuntime.tensorRuns w_0_0 w_21_0 w_22_0 ∧
  MxxRuntime.tensorRuns w_0_0 w_27_0 w_28_0 ∧
  outputs = (w_22_0, (w_28_0, ()))

abbrev scope_818.constraints_2 (backend : MxxRuntime.BackendContext) (i_3 : Nat) (w_13_0 : mxxMat1) (w_15_0 : mxxMat1) (w_2_0 : Int) (w_5_0 : mxxMat3) (w_6_0 : mxxMat1) (w_7_0 : mxxMat3) (w_8_0 : mxxMat3) (w_9_0 : mxxMat4) (w_10_0 : mxxMat4) (w_14_0 : mxxMat3) (w_16_0 : mxxMat3) (w_17_0 : mxxMat3) (w_18_0 : mxxMat4) : Prop :=
  (Int.fmod ((Int.ofNat i_3)) (25)) < (1 + (Int.fmod ((Int.ofNat i_3)) (25))) ∧
  (1 + (Int.fmod ((Int.ofNat i_3)) (25))) ≤ 25 ∧
  MxxRuntime.sliceMatrix w_6_0 0 1 (Int.fmod ((Int.ofNat i_3)) (25)) (1 + (Int.fmod ((Int.ofNat i_3)) (25))) w_7_0 ∧
  0 ≤ w_2_0 ∧
  w_2_0 < 2 ∧
  2 = 2 ∧
  MxxRuntime.select w_2_0 [w_5_0, w_7_0] w_8_0 ∧
  MxxRuntime.gadgetDecomposeRuns backend 4096 25 w_8_0 w_9_0 ∧
  MxxRuntime.compactCenteredRebaseRuns 2048 w_9_0 w_10_0 ∧
  0 ≤ 0 ∧
  0 < 1 ∧
  1 ≤ 1 ∧
  (25) ≠ 0 ∧
  (25) ≠ 0 ∧
  0 ≤ (Int.fmod ((Int.ofNat i_3)) (25)) ∧
  (Int.fmod ((Int.ofNat i_3)) (25)) < (1 + (Int.fmod ((Int.ofNat i_3)) (25))) ∧
  (1 + (Int.fmod ((Int.ofNat i_3)) (25))) ≤ 25 ∧
  MxxRuntime.sliceMatrix w_13_0 0 1 (Int.fmod ((Int.ofNat i_3)) (25)) (1 + (Int.fmod ((Int.ofNat i_3)) (25))) w_14_0 ∧
  0 ≤ 0 ∧
  0 < 1 ∧
  1 ≤ 1 ∧
  (25) ≠ 0 ∧
  (25) ≠ 0 ∧
  0 ≤ (Int.fmod ((Int.ofNat i_3)) (25)) ∧
  (Int.fmod ((Int.ofNat i_3)) (25)) < (1 + (Int.fmod ((Int.ofNat i_3)) (25))) ∧
  (1 + (Int.fmod ((Int.ofNat i_3)) (25))) ≤ 25 ∧
  MxxRuntime.sliceMatrix w_15_0 0 1 (Int.fmod ((Int.ofNat i_3)) (25)) (1 + (Int.fmod ((Int.ofNat i_3)) (25))) w_16_0 ∧
  0 ≤ w_2_0 ∧
  w_2_0 < 2 ∧
  2 = 2 ∧
  MxxRuntime.select w_2_0 [w_14_0, w_16_0] w_17_0 ∧
  MxxRuntime.gadgetDecomposeRuns backend 4096 25 w_17_0 w_18_0

abbrev scope_818.constraints_1 (hashModel : MxxRuntime.HashModel) (i_0 : Nat) (i_1 : Nat) (i_2 : Nat) (i_3 : Nat) (w_3_0 : ByteArray) (w_4_0 : mxxMat1) (w_5_0 : mxxMat3) (w_6_0 : mxxMat1) : Prop :=
  (Int.fmod ((Int.ofNat i_3)) (25)) < (1 + (Int.fmod ((Int.ofNat i_3)) (25))) ∧
  (1 + (Int.fmod ((Int.ofNat i_3)) (25))) ≤ 25 ∧
  MxxRuntime.sliceMatrix w_4_0 0 1 (Int.fmod ((Int.ofNat i_3)) (25)) (1 + (Int.fmod ((Int.ofNat i_3)) (25))) w_5_0 ∧
  (5500) ≠ 0 ∧
  (5500) ≠ 0 ∧
  (5) ≠ 0 ∧
  (25) ≠ 0 ∧
  (5500) ≠ 0 ∧
  (5) ≠ 0 ∧
  (5500) ≠ 0 ∧
  (5) ≠ 0 ∧
  (25) ≠ 0 ∧
  (44000) ≠ 0 ∧
  (5500) ≠ 0 ∧
  (5500) ≠ 0 ∧
  (5) ≠ 0 ∧
  (25) ≠ 0 ∧
  (5500) ≠ 0 ∧
  (5) ≠ 0 ∧
  (5500) ≠ 0 ∧
  (5) ≠ 0 ∧
  (25) ≠ 0 ∧
  (44000) ≠ 0 ∧
  (2) ≠ 0 ∧
  (2) ≠ 0 ∧
  MxxRuntime.hashSample (hashModel) ([114, 110, 115, 45, 98, 103, 103, 47, 114, 104, 115, 47, 82, 104, 115, 73, 100, 40, 53, 41, 47, 48, 47, 49]) ([.bytes [112, 97, 114, 97, 109, 101, 116, 101, 114, 115], .decimal (mxxNat4), .bytes [112, 114, 111, 103, 114, 97, 109], .decimal (mxxNat6), .bytes [109, 101, 109, 98, 101, 114], .integer ((((1 + (Int.ofNat i_2)) + (2 * (Int.fdiv (((((5000 * (Int.fdiv (44000) (5500))) + ((125 * (Int.fdiv (44000) (5500))) * (Int.fdiv ((Int.fdiv ((Int.ofNat i_1)) (5))) (25)))) + ((25 * (Int.fdiv (44000) (5500))) * (Int.fmod ((Int.ofNat i_1)) (5)))) + ((Int.fdiv (44000) (5500)) * (Int.fmod ((Int.fdiv ((Int.ofNat i_1)) (5))) (25))))) (44000)))) + (2 * (Int.fmod (((((5000 * (Int.fdiv (44000) (5500))) + ((125 * (Int.fdiv (44000) (5500))) * (Int.fdiv ((Int.fdiv ((Int.ofNat i_1)) (5))) (25)))) + ((25 * (Int.fdiv (44000) (5500))) * (Int.fmod ((Int.ofNat i_1)) (5)))) + ((Int.fdiv (44000) (5500)) * (Int.fmod ((Int.fdiv ((Int.ofNat i_1)) (5))) (25))))) (44000))))), .bytes [100, 111, 109, 97, 105, 110], .u64Le ((Int.fdiv ((Int.ofNat i_0)) (2))), .u64Le ((Int.fmod ((Int.ofNat i_0)) (2))), .bytes [99, 111, 109, 112, 111, 110, 101, 110, 116], .u64Le (1)]) (w_3_0) w_6_0 ∧
  0 ≤ 0 ∧
  0 < 1 ∧
  1 ≤ 1 ∧
  (25) ≠ 0 ∧
  (25) ≠ 0 ∧
  0 ≤ (Int.fmod ((Int.ofNat i_3)) (25))

abbrev scope_818.constraints_0 (hashModel : MxxRuntime.HashModel) (i_0 : Nat) (i_1 : Nat) (i_2 : Nat) (i_3 : Nat) (w_3_0 : ByteArray) (w_4_0 : mxxMat1) : Prop :=
  0 ≤ ((Int.ofNat i_3)) ∧
  ((Int.ofNat i_3)) < 50 ∧
  (25) ≠ 0 ∧
  (5500) ≠ 0 ∧
  (5500) ≠ 0 ∧
  (5) ≠ 0 ∧
  (25) ≠ 0 ∧
  (5500) ≠ 0 ∧
  (5) ≠ 0 ∧
  (5500) ≠ 0 ∧
  (5) ≠ 0 ∧
  (25) ≠ 0 ∧
  (44000) ≠ 0 ∧
  (5500) ≠ 0 ∧
  (5500) ≠ 0 ∧
  (5) ≠ 0 ∧
  (25) ≠ 0 ∧
  (5500) ≠ 0 ∧
  (5) ≠ 0 ∧
  (5500) ≠ 0 ∧
  (5) ≠ 0 ∧
  (25) ≠ 0 ∧
  (44000) ≠ 0 ∧
  (2) ≠ 0 ∧
  (2) ≠ 0 ∧
  MxxRuntime.hashSample (hashModel) ([114, 110, 115, 45, 98, 103, 103, 47, 114, 104, 115, 47, 82, 104, 115, 73, 100, 40, 53, 41, 47, 48, 47, 49]) ([.bytes [112, 97, 114, 97, 109, 101, 116, 101, 114, 115], .decimal (mxxNat4), .bytes [112, 114, 111, 103, 114, 97, 109], .decimal (mxxNat6), .bytes [109, 101, 109, 98, 101, 114], .integer ((((1 + (Int.ofNat i_2)) + (2 * (Int.fdiv (((((5000 * (Int.fdiv (44000) (5500))) + ((125 * (Int.fdiv (44000) (5500))) * (Int.fdiv ((Int.fdiv ((Int.ofNat i_1)) (5))) (25)))) + ((25 * (Int.fdiv (44000) (5500))) * (Int.fmod ((Int.ofNat i_1)) (5)))) + ((Int.fdiv (44000) (5500)) * (Int.fmod ((Int.fdiv ((Int.ofNat i_1)) (5))) (25))))) (44000)))) + (2 * (Int.fmod (((((5000 * (Int.fdiv (44000) (5500))) + ((125 * (Int.fdiv (44000) (5500))) * (Int.fdiv ((Int.fdiv ((Int.ofNat i_1)) (5))) (25)))) + ((25 * (Int.fdiv (44000) (5500))) * (Int.fmod ((Int.ofNat i_1)) (5)))) + ((Int.fdiv (44000) (5500)) * (Int.fmod ((Int.fdiv ((Int.ofNat i_1)) (5))) (25))))) (44000))))), .bytes [100, 111, 109, 97, 105, 110], .u64Le ((Int.fdiv ((Int.ofNat i_0)) (2))), .u64Le ((Int.fmod ((Int.ofNat i_0)) (2))), .bytes [99, 111, 109, 112, 111, 110, 101, 110, 116], .u64Le (0)]) (w_3_0) w_4_0 ∧
  0 ≤ 0 ∧
  0 < 1 ∧
  1 ≤ 1 ∧
  (25) ≠ 0 ∧
  (25) ≠ 0 ∧
  0 ≤ (Int.fmod ((Int.ofNat i_3)) (25))

def scope_818 (backend : MxxRuntime.BackendContext) (hashModel : MxxRuntime.HashModel) (params : Params) (i_0 : Nat) (i_1 : Nat) (i_2 : Nat) (i_3 : Nat) (inputs : mxxMat1 × ByteArray × mxxMat1 × mxxMat1 × mxxMat1 × mxxMat1 × mxxMat1 × Unit) (outputs : mxxMat2 × mxxMat2 × Unit) : Prop :=
  let _params := params
  let _backend := backend
  let w_1_0 : mxxMat1 := inputs.1
  let w_3_0 : ByteArray := inputs.2.1
  let w_12_0 : mxxMat1 := inputs.2.2.1
  let w_13_0 : mxxMat1 := inputs.2.2.2.1
  let w_15_0 : mxxMat1 := inputs.2.2.2.2.1
  let w_23_0 : mxxMat1 := inputs.2.2.2.2.2.1
  let w_25_0 : mxxMat1 := inputs.2.2.2.2.2.2.1
  let w_0_0 : mxxMat2 := (MxxRuntime.unitRow ((Int.ofNat i_3)) : mxxMat2)
  let w_2_0 : Int := (Int.fdiv ((Int.ofNat i_3)) (25))
  ∃ (w_4_0 : mxxMat1),
    ∃ (w_5_0 : mxxMat3),
      ∃ (w_6_0 : mxxMat1),
        ∃ (w_7_0 : mxxMat3),
          ∃ (w_8_0 : mxxMat3),
            ∃ (w_9_0 : mxxMat4),
              ∃ (w_10_0 : mxxMat4),
                let w_11_0 : mxxMat3 := MxxRuntime.matrixMul w_1_0 w_10_0
                ∃ (w_14_0 : mxxMat3),
                  ∃ (w_16_0 : mxxMat3),
                    ∃ (w_17_0 : mxxMat3),
                      ∃ (w_18_0 : mxxMat4),
                        ∃ (w_19_0 : mxxMat4),
                          let w_20_0 : mxxMat3 := MxxRuntime.matrixMul w_12_0 w_19_0
                          let w_21_0 : mxxMat3 := MxxRuntime.matrixAdd w_11_0 w_20_0
                          ∃ (w_22_0 : mxxMat2),
                            let w_24_0 : mxxMat3 := MxxRuntime.matrixMul w_23_0 w_10_0
                            let w_26_0 : mxxMat3 := MxxRuntime.matrixMul w_25_0 w_19_0
                            let w_27_0 : mxxMat3 := MxxRuntime.matrixAdd w_24_0 w_26_0
                            ∃ (w_28_0 : mxxMat2),
                              scope_818.constraints_0 hashModel i_0 i_1 i_2 i_3 w_3_0 w_4_0 ∧
    scope_818.constraints_1 hashModel i_0 i_1 i_2 i_3 w_3_0 w_4_0 w_5_0 w_6_0 ∧
    scope_818.constraints_2 backend i_3 w_13_0 w_15_0 w_2_0 w_5_0 w_6_0 w_7_0 w_8_0 w_9_0 w_10_0 w_14_0 w_16_0 w_17_0 w_18_0 ∧
    scope_818.constraints_3 w_0_0 w_18_0 w_19_0 w_21_0 w_22_0 w_27_0 w_28_0 outputs

abbrev scope_1543.constraints_0 (w_1_0 : Fin 50 → mxxMat2) (w_8_0 : Fin 50 → mxxMat2) (w_4_0 : Int) (w_5_0 : mxxMat2) (w_6_0 : mxxMat2) (w_9_0 : mxxMat2) (w_10_0 : mxxMat2) (outputs : mxxMat2 × mxxMat2 × Unit) : Prop :=
  0 ≤ w_4_0 ∧
  w_4_0 < 50 ∧
  MxxRuntime.familyGetDynamic w_1_0 w_4_0 w_5_0 ∧
  0 ≤ w_4_0 ∧
  w_4_0 < 50 ∧
  MxxRuntime.familyGetDynamic w_8_0 w_4_0 w_9_0 ∧
  outputs = (w_6_0, (w_10_0, ()))

def scope_1543 (backend : MxxRuntime.BackendContext) (_ : MxxRuntime.HashModel) (params : Params) (_ : Nat) (_ : Nat) (_ : Nat) (i_3 : Nat) (inputs : mxxMat2 × mxxMat2 × (Fin 50 → mxxMat2) × (Fin 50 → mxxMat2) × Unit) (outputs : mxxMat2 × mxxMat2 × Unit) : Prop :=
  let _params := params
  let _backend := backend
  let w_0_0 : mxxMat2 := inputs.1
  let w_7_0 : mxxMat2 := inputs.2.1
  let w_1_0 : Fin 50 → mxxMat2 := inputs.2.2.1
  let w_8_0 : Fin 50 → mxxMat2 := inputs.2.2.2.1
  let w_2_0 : Int := (Int.ofNat i_3)
  let w_3_0 : Int := 2
  let w_4_0 : Int := (w_2_0 + w_3_0)
  ∃ (w_5_0 : mxxMat2),
    let w_6_0 : mxxMat2 := MxxRuntime.matrixAdd w_0_0 w_5_0
    ∃ (w_9_0 : mxxMat2),
      let w_10_0 : mxxMat2 := MxxRuntime.matrixAdd w_7_0 w_9_0
      scope_1543.constraints_0 w_1_0 w_8_0 w_4_0 w_5_0 w_6_0 w_9_0 w_10_0 outputs

set_option genInjectivity false in
set_option genSizeOf false in
structure scope_1311.Witness where
  w_6_0 : Int
  w_7_0 : Fin 50 → mxxMat2
  w_7_1 : Fin 50 → mxxMat2
  w_8_0 : mxxMat2
  w_9_0 : mxxMat2
  w_11_0 : mxxMat2
  w_12_0 : mxxMat2
  w_14_0 : mxxMat2
  w_14_1 : mxxMat2
  w_15_0 : mxxMat1
  w_17_0 : mxxMat1
  w_20_0 : mxxMat1
  w_22_0 : mxxMat1
  w_23_0 : mxxMat1
  w_24_0 : mxxMat1
  w_25_0 : Fin 50 → mxxMat2
  w_25_1 : Fin 50 → mxxMat2
  w_26_0 : mxxMat2
  w_27_0 : mxxMat2
  w_29_0 : mxxMat2
  w_30_0 : mxxMat2
  w_32_0 : mxxMat2
  w_32_1 : mxxMat2
  w_33_0 : mxxMat1
  w_36_0 : mxxMat1
  w_39_0 : mxxMat1
  w_42_0 : mxxMat1

abbrev scope_1311.constraints_3 (w_32_0 : mxxMat2) (w_32_1 : mxxMat2) (w_33_0 : mxxMat1) (w_34_0 : mxxMat1) (w_36_0 : mxxMat1) (w_37_0 : mxxMat1) (w_39_0 : mxxMat1) (w_40_0 : mxxMat1) (w_42_0 : mxxMat1) (w_43_0 : mxxMat1) (outputs : mxxMat1 × mxxMat1 × mxxMat1 × mxxMat1 × Unit) : Prop :=
  0 ≤ 0 ∧
  0 < 25 ∧
  25 ≤ 50 ∧
  MxxRuntime.sliceMatrix w_32_0 0 1 0 25 w_33_0 ∧
  0 ≤ 0 ∧
  0 < 1 ∧
  1 ≤ 1 ∧
  0 ≤ 25 ∧
  25 < 50 ∧
  50 ≤ 50 ∧
  MxxRuntime.sliceMatrix w_32_0 0 1 25 50 w_36_0 ∧
  0 ≤ 0 ∧
  0 < 1 ∧
  1 ≤ 1 ∧
  0 ≤ 0 ∧
  0 < 25 ∧
  25 ≤ 50 ∧
  MxxRuntime.sliceMatrix w_32_1 0 1 0 25 w_39_0 ∧
  0 ≤ 0 ∧
  0 < 1 ∧
  1 ≤ 1 ∧
  0 ≤ 25 ∧
  25 < 50 ∧
  50 ≤ 50 ∧
  MxxRuntime.sliceMatrix w_32_1 0 1 25 50 w_42_0 ∧
  outputs = (w_34_0, (w_37_0, (w_40_0, (w_43_0, ()))))

abbrev scope_1311.constraints_2 (backend : MxxRuntime.BackendContext) (hashModel : MxxRuntime.HashModel) (params : Params) (i_0 : Nat) (i_1 : Nat) (i_2 : Nat) (w_16_0 : ByteArray) (w_18_0 : Fin 88000 → mxxMat1) (w_21_0 : Fin 88000 → mxxMat1) (w_14_1 : mxxMat2) (w_15_0 : mxxMat1) (w_17_0 : mxxMat1) (w_19_0 : Int) (w_20_0 : mxxMat1) (w_22_0 : mxxMat1) (w_23_0 : mxxMat1) (w_24_0 : mxxMat1) (w_25_0 : Fin 50 → mxxMat2) (w_25_1 : Fin 50 → mxxMat2) (w_26_0 : mxxMat2) (w_27_0 : mxxMat2) (w_28_0 : mxxMat2) (w_29_0 : mxxMat2) (w_30_0 : mxxMat2) (w_31_0 : mxxMat2) (w_32_0 : mxxMat2) (w_32_1 : mxxMat2) : Prop :=
  (44000) ≠ 0 ∧
  0 ≤ w_19_0 ∧
  w_19_0 < 88000 ∧
  MxxRuntime.familyGetDynamic w_18_0 w_19_0 w_20_0 ∧
  0 ≤ w_19_0 ∧
  w_19_0 < 88000 ∧
  MxxRuntime.familyGetDynamic w_21_0 w_19_0 w_22_0 ∧
  0 ≤ 0 ∧
  0 < 1 ∧
  1 ≤ 1 ∧
  0 ≤ 0 ∧
  0 < 25 ∧
  25 ≤ 50 ∧
  MxxRuntime.sliceMatrix w_14_1 0 1 0 25 w_23_0 ∧
  0 ≤ 0 ∧
  0 < 1 ∧
  1 ≤ 1 ∧
  0 ≤ 25 ∧
  25 < 50 ∧
  50 ≤ 50 ∧
  MxxRuntime.sliceMatrix w_14_1 0 1 25 50 w_24_0 ∧
  (50) = 50 ∧
  (∀ i : Fin 50, scope_818 backend hashModel params i_0 i_1 i_2 i (w_15_0, (w_16_0, (w_17_0, (w_20_0, (w_22_0, (w_23_0, (w_24_0, ()))))))) ((w_25_0 i), ((w_25_1 i), ()))) ∧
  MxxRuntime.familyGetStatic w_25_0 (0) w_26_0 ∧
  MxxRuntime.familyGetStatic w_25_0 (1) w_27_0 ∧
  MxxRuntime.familyGetStatic w_25_1 (0) w_29_0 ∧
  MxxRuntime.familyGetStatic w_25_1 (1) w_30_0 ∧
  0 ≤ (48) ∧
  MxxIR.IterRuns (fun (i : Nat) (current next : mxxMat2 × mxxMat2 × Unit) => scope_1543 backend hashModel params i_0 i_1 i_2 i (current.1, (current.2.1, (w_25_0, (w_25_1, ())))) next) (Int.toNat (48)) (w_28_0, (w_31_0, ())) (w_32_0, (w_32_1, ())) ∧
  0 ≤ 0 ∧
  0 < 1 ∧
  1 ≤ 1

abbrev scope_1311.constraints_1 (w_14_0 : mxxMat2) (w_15_0 : mxxMat1) (w_17_0 : mxxMat1) : Prop :=
  0 < 1 ∧
  1 ≤ 1 ∧
  0 ≤ 0 ∧
  0 < 25 ∧
  25 ≤ 50 ∧
  MxxRuntime.sliceMatrix w_14_0 0 1 0 25 w_15_0 ∧
  0 ≤ 0 ∧
  0 < 1 ∧
  1 ≤ 1 ∧
  0 ≤ 25 ∧
  25 < 50 ∧
  50 ≤ 50 ∧
  MxxRuntime.sliceMatrix w_14_0 0 1 25 50 w_17_0 ∧
  (5500) ≠ 0 ∧
  (5500) ≠ 0 ∧
  (5) ≠ 0 ∧
  (25) ≠ 0 ∧
  (5500) ≠ 0 ∧
  (5) ≠ 0 ∧
  (5500) ≠ 0 ∧
  (5) ≠ 0 ∧
  (25) ≠ 0 ∧
  (44000) ≠ 0 ∧
  (5500) ≠ 0 ∧
  (5500) ≠ 0 ∧
  (5) ≠ 0 ∧
  (25) ≠ 0 ∧
  (5500) ≠ 0 ∧
  (5) ≠ 0 ∧
  (5500) ≠ 0 ∧
  (5) ≠ 0 ∧
  (25) ≠ 0

abbrev scope_1311.constraints_0 (backend : MxxRuntime.BackendContext) (hashModel : MxxRuntime.HashModel) (params : Params) (i_0 : Nat) (i_1 : Nat) (i_2 : Nat) (w_1_0 : ByteArray) (w_2_0 : Fin 176000 → Int) (w_5_0 : Int) (w_6_0 : Int) (w_7_0 : Fin 50 → mxxMat2) (w_7_1 : Fin 50 → mxxMat2) (w_8_0 : mxxMat2) (w_9_0 : mxxMat2) (w_10_0 : mxxMat2) (w_11_0 : mxxMat2) (w_12_0 : mxxMat2) (w_13_0 : mxxMat2) (w_14_0 : mxxMat2) (w_14_1 : mxxMat2) : Prop :=
  (5500) ≠ 0 ∧
  (5500) ≠ 0 ∧
  (5) ≠ 0 ∧
  (25) ≠ 0 ∧
  (5500) ≠ 0 ∧
  (5) ≠ 0 ∧
  (5500) ≠ 0 ∧
  (5) ≠ 0 ∧
  (25) ≠ 0 ∧
  (44000) ≠ 0 ∧
  (5500) ≠ 0 ∧
  (5500) ≠ 0 ∧
  (5) ≠ 0 ∧
  (25) ≠ 0 ∧
  (5500) ≠ 0 ∧
  (5) ≠ 0 ∧
  (5500) ≠ 0 ∧
  (5) ≠ 0 ∧
  (25) ≠ 0 ∧
  (44000) ≠ 0 ∧
  0 ≤ w_5_0 ∧
  w_5_0 < 176000 ∧
  MxxRuntime.familyGetDynamic w_2_0 w_5_0 w_6_0 ∧
  (50) = 50 ∧
  (∀ i : Fin 50, scope_817 backend hashModel params i_0 i_1 i_2 i (w_1_0, (w_6_0, ())) ((w_7_0 i), ((w_7_1 i), ()))) ∧
  MxxRuntime.familyGetStatic w_7_0 (0) w_8_0 ∧
  MxxRuntime.familyGetStatic w_7_0 (1) w_9_0 ∧
  MxxRuntime.familyGetStatic w_7_1 (0) w_11_0 ∧
  MxxRuntime.familyGetStatic w_7_1 (1) w_12_0 ∧
  0 ≤ (48) ∧
  MxxIR.IterRuns (fun (i : Nat) (current next : mxxMat2 × mxxMat2 × Unit) => scope_1542 backend hashModel params i_0 i_1 i_2 i (current.1, (current.2.1, (w_7_0, (w_7_1, ())))) next) (Int.toNat (48)) (w_10_0, (w_13_0, ())) (w_14_0, (w_14_1, ())) ∧
  0 ≤ 0

abbrev scope_1311.body (backend : MxxRuntime.BackendContext) (hashModel : MxxRuntime.HashModel) (params : Params) (i_0 : Nat) (i_1 : Nat) (i_2 : Nat) (inputs : mxxMat1 × mxxMat1 × mxxMat1 × mxxMat1 × ByteArray × (Fin 176000 → Int) × Int × ByteArray × (Fin 88000 → mxxMat1) × (Fin 88000 → mxxMat1) × Unit) (outputs : mxxMat1 × mxxMat1 × mxxMat1 × mxxMat1 × Unit) (witness : scope_1311.Witness) : Prop :=
  let _params := params
  let _backend := backend
  let w_0_0 : mxxMat1 := inputs.1
  let w_35_0 : mxxMat1 := inputs.2.1
  let w_38_0 : mxxMat1 := inputs.2.2.1
  let w_41_0 : mxxMat1 := inputs.2.2.2.1
  let w_1_0 : ByteArray := inputs.2.2.2.2.1
  let w_2_0 : Fin 176000 → Int := inputs.2.2.2.2.2.1
  let w_3_0 : Int := inputs.2.2.2.2.2.2.1
  let w_16_0 : ByteArray := inputs.2.2.2.2.2.2.2.1
  let w_18_0 : Fin 88000 → mxxMat1 := inputs.2.2.2.2.2.2.2.2.1
  let w_21_0 : Fin 88000 → mxxMat1 := inputs.2.2.2.2.2.2.2.2.2.1
  let w_4_0 : Int := (((1 + (Int.ofNat i_2)) + (2 * (Int.fdiv (((((5000 * (Int.fdiv (44000) (5500))) + ((125 * (Int.fdiv (44000) (5500))) * (Int.fdiv ((Int.fdiv ((Int.ofNat i_1)) (5))) (25)))) + ((25 * (Int.fdiv (44000) (5500))) * (Int.fmod ((Int.ofNat i_1)) (5)))) + ((Int.fdiv (44000) (5500)) * (Int.fmod ((Int.fdiv ((Int.ofNat i_1)) (5))) (25))))) (44000)))) + (2 * (Int.fmod (((((5000 * (Int.fdiv (44000) (5500))) + ((125 * (Int.fdiv (44000) (5500))) * (Int.fdiv ((Int.fdiv ((Int.ofNat i_1)) (5))) (25)))) + ((25 * (Int.fdiv (44000) (5500))) * (Int.fmod ((Int.ofNat i_1)) (5)))) + ((Int.fdiv (44000) (5500)) * (Int.fmod ((Int.fdiv ((Int.ofNat i_1)) (5))) (25))))) (44000))))
  let w_5_0 : Int := (w_3_0 + w_4_0)
  let w_6_0 := witness.w_6_0
  let w_7_0 := witness.w_7_0
  let w_7_1 := witness.w_7_1
  let w_8_0 := witness.w_8_0
  let w_9_0 := witness.w_9_0
  let w_10_0 : mxxMat2 := MxxRuntime.matrixAdd w_8_0 w_9_0
  let w_11_0 := witness.w_11_0
  let w_12_0 := witness.w_12_0
  let w_13_0 : mxxMat2 := MxxRuntime.matrixAdd w_11_0 w_12_0
  let w_14_0 := witness.w_14_0
  let w_14_1 := witness.w_14_1
  let w_15_0 := witness.w_15_0
  let w_17_0 := witness.w_17_0
  let w_19_0 : Int := (((1 + (Int.ofNat i_2)) + (2 * (Int.fdiv (((((5000 * (Int.fdiv (44000) (5500))) + ((125 * (Int.fdiv (44000) (5500))) * (Int.fdiv ((Int.fdiv ((Int.ofNat i_1)) (5))) (25)))) + ((25 * (Int.fdiv (44000) (5500))) * (Int.fmod ((Int.ofNat i_1)) (5)))) + ((Int.fdiv (44000) (5500)) * (Int.fmod ((Int.fdiv ((Int.ofNat i_1)) (5))) (25))))) (44000)))) + (2 * (Int.fmod (((((5000 * (Int.fdiv (44000) (5500))) + ((125 * (Int.fdiv (44000) (5500))) * (Int.fdiv ((Int.fdiv ((Int.ofNat i_1)) (5))) (25)))) + ((25 * (Int.fdiv (44000) (5500))) * (Int.fmod ((Int.ofNat i_1)) (5)))) + ((Int.fdiv (44000) (5500)) * (Int.fmod ((Int.fdiv ((Int.ofNat i_1)) (5))) (25))))) (44000))))
  let w_20_0 := witness.w_20_0
  let w_22_0 := witness.w_22_0
  let w_23_0 := witness.w_23_0
  let w_24_0 := witness.w_24_0
  let w_25_0 := witness.w_25_0
  let w_25_1 := witness.w_25_1
  let w_26_0 := witness.w_26_0
  let w_27_0 := witness.w_27_0
  let w_28_0 : mxxMat2 := MxxRuntime.matrixAdd w_26_0 w_27_0
  let w_29_0 := witness.w_29_0
  let w_30_0 := witness.w_30_0
  let w_31_0 : mxxMat2 := MxxRuntime.matrixAdd w_29_0 w_30_0
  let w_32_0 := witness.w_32_0
  let w_32_1 := witness.w_32_1
  let w_33_0 := witness.w_33_0
  let w_34_0 : mxxMat1 := MxxRuntime.matrixAdd w_0_0 w_33_0
  let w_36_0 := witness.w_36_0
  let w_37_0 : mxxMat1 := MxxRuntime.matrixAdd w_35_0 w_36_0
  let w_39_0 := witness.w_39_0
  let w_40_0 : mxxMat1 := MxxRuntime.matrixAdd w_38_0 w_39_0
  let w_42_0 := witness.w_42_0
  let w_43_0 : mxxMat1 := MxxRuntime.matrixAdd w_41_0 w_42_0
  scope_1311.constraints_0 backend hashModel params i_0 i_1 i_2 w_1_0 w_2_0 w_5_0 w_6_0 w_7_0 w_7_1 w_8_0 w_9_0 w_10_0 w_11_0 w_12_0 w_13_0 w_14_0 w_14_1 ∧
    scope_1311.constraints_1 w_14_0 w_15_0 w_17_0 ∧
    scope_1311.constraints_2 backend hashModel params i_0 i_1 i_2 w_16_0 w_18_0 w_21_0 w_14_1 w_15_0 w_17_0 w_19_0 w_20_0 w_22_0 w_23_0 w_24_0 w_25_0 w_25_1 w_26_0 w_27_0 w_28_0 w_29_0 w_30_0 w_31_0 w_32_0 w_32_1 ∧
    scope_1311.constraints_3 w_32_0 w_32_1 w_33_0 w_34_0 w_36_0 w_37_0 w_39_0 w_40_0 w_42_0 w_43_0 outputs

def scope_1311 (backend : MxxRuntime.BackendContext) (hashModel : MxxRuntime.HashModel) (params : Params) (i_0 : Nat) (i_1 : Nat) (i_2 : Nat) (inputs : mxxMat1 × mxxMat1 × mxxMat1 × mxxMat1 × ByteArray × (Fin 176000 → Int) × Int × ByteArray × (Fin 88000 → mxxMat1) × (Fin 88000 → mxxMat1) × Unit) (outputs : mxxMat1 × mxxMat1 × mxxMat1 × mxxMat1 × Unit) : Prop :=
  ∃ witness : scope_1311.Witness,
    scope_1311.body backend hashModel params i_0 i_1 i_2 inputs outputs witness

abbrev scope_643.constraints_1 (backend : MxxRuntime.BackendContext) (hashModel : MxxRuntime.HashModel) (i_0 : Nat) (i_2 : Nat) (w_1_0 : ByteArray) (w_2_0 : Int) (w_14_0 : mxxMat1) (w_16_0 : mxxMat1) (w_0_0 : mxxMat2) (w_4_0 : Int) (w_15_0 : mxxMat3) (w_17_0 : mxxMat3) (w_18_0 : mxxMat3) (w_19_0 : mxxMat4) (w_20_0 : mxxMat4) (w_22_0 : mxxMat3) (w_23_0 : mxxMat2) (w_24_0 : mxxMat1) (w_26_0 : mxxMat1) (w_28_0 : mxxMat3) (w_29_0 : mxxMat2) (outputs : mxxMat2 × mxxMat2 × Unit) : Prop :=
  0 < 1 ∧
  1 ≤ 1 ∧
  (25) ≠ 0 ∧
  (25) ≠ 0 ∧
  0 ≤ (Int.fmod ((Int.ofNat i_2)) (25)) ∧
  (Int.fmod ((Int.ofNat i_2)) (25)) < (1 + (Int.fmod ((Int.ofNat i_2)) (25))) ∧
  (1 + (Int.fmod ((Int.ofNat i_2)) (25))) ≤ 25 ∧
  MxxRuntime.sliceMatrix w_14_0 0 1 (Int.fmod ((Int.ofNat i_2)) (25)) (1 + (Int.fmod ((Int.ofNat i_2)) (25))) w_15_0 ∧
  0 ≤ 0 ∧
  0 < 1 ∧
  1 ≤ 1 ∧
  (25) ≠ 0 ∧
  (25) ≠ 0 ∧
  0 ≤ (Int.fmod ((Int.ofNat i_2)) (25)) ∧
  (Int.fmod ((Int.ofNat i_2)) (25)) < (1 + (Int.fmod ((Int.ofNat i_2)) (25))) ∧
  (1 + (Int.fmod ((Int.ofNat i_2)) (25))) ≤ 25 ∧
  MxxRuntime.sliceMatrix w_16_0 0 1 (Int.fmod ((Int.ofNat i_2)) (25)) (1 + (Int.fmod ((Int.ofNat i_2)) (25))) w_17_0 ∧
  0 ≤ w_4_0 ∧
  w_4_0 < 2 ∧
  2 = 2 ∧
  MxxRuntime.select w_4_0 [w_15_0, w_17_0] w_18_0 ∧
  MxxRuntime.gadgetDecomposeRuns backend 4096 25 w_18_0 w_19_0 ∧
  MxxRuntime.compactCenteredRebaseRuns 2048 w_19_0 w_20_0 ∧
  MxxRuntime.tensorRuns w_0_0 w_22_0 w_23_0 ∧
  (2) ≠ 0 ∧
  MxxRuntime.hashSample (hashModel) ([114, 110, 115, 45, 98, 103, 103, 47, 114, 111, 111, 116, 45, 105, 110, 112, 117, 116, 47, 100, 105, 111, 50, 47, 108, 97, 98, 101, 108, 45, 48]) ([.bytes [109, 101, 109, 98, 101, 114], .integer w_2_0, .bytes [100, 111, 109, 97, 105, 110], .u64Le ((Int.fdiv ((Int.ofNat i_0)) (2))), .bytes [99, 111, 109, 112, 111, 110, 101, 110, 116], .u64Le (2)]) (w_1_0) w_24_0 ∧
  (2) ≠ 0 ∧
  MxxRuntime.hashSample (hashModel) ([114, 110, 115, 45, 98, 103, 103, 47, 114, 111, 111, 116, 45, 105, 110, 112, 117, 116, 47, 100, 105, 111, 50, 47, 108, 97, 98, 101, 108, 45, 48]) ([.bytes [109, 101, 109, 98, 101, 114], .integer w_2_0, .bytes [100, 111, 109, 97, 105, 110], .u64Le ((Int.fdiv ((Int.ofNat i_0)) (2))), .bytes [99, 111, 109, 112, 111, 110, 101, 110, 116], .u64Le (3)]) (w_1_0) w_26_0 ∧
  MxxRuntime.tensorRuns w_0_0 w_28_0 w_29_0 ∧
  outputs = (w_23_0, (w_29_0, ()))

abbrev scope_643.constraints_0 (backend : MxxRuntime.BackendContext) (hashModel : MxxRuntime.HashModel) (i_0 : Nat) (i_2 : Nat) (w_1_0 : ByteArray) (w_2_0 : Int) (w_5_0 : mxxMat1) (w_7_0 : mxxMat1) (w_3_0 : mxxMat1) (w_4_0 : Int) (w_6_0 : mxxMat3) (w_8_0 : mxxMat3) (w_9_0 : mxxMat3) (w_10_0 : mxxMat4) (w_11_0 : mxxMat4) (w_13_0 : mxxMat1) : Prop :=
  0 ≤ ((Int.ofNat i_2)) ∧
  ((Int.ofNat i_2)) < 50 ∧
  (2) ≠ 0 ∧
  MxxRuntime.hashSample (hashModel) ([114, 110, 115, 45, 98, 103, 103, 47, 114, 111, 111, 116, 45, 105, 110, 112, 117, 116, 47, 100, 105, 111, 50, 47, 108, 97, 98, 101, 108, 45, 48]) ([.bytes [109, 101, 109, 98, 101, 114], .integer w_2_0, .bytes [100, 111, 109, 97, 105, 110], .u64Le ((Int.fdiv ((Int.ofNat i_0)) (2))), .bytes [99, 111, 109, 112, 111, 110, 101, 110, 116], .u64Le (0)]) (w_1_0) w_3_0 ∧
  (25) ≠ 0 ∧
  0 ≤ 0 ∧
  0 < 1 ∧
  1 ≤ 1 ∧
  (25) ≠ 0 ∧
  (25) ≠ 0 ∧
  0 ≤ (Int.fmod ((Int.ofNat i_2)) (25)) ∧
  (Int.fmod ((Int.ofNat i_2)) (25)) < (1 + (Int.fmod ((Int.ofNat i_2)) (25))) ∧
  (1 + (Int.fmod ((Int.ofNat i_2)) (25))) ≤ 25 ∧
  MxxRuntime.sliceMatrix w_5_0 0 1 (Int.fmod ((Int.ofNat i_2)) (25)) (1 + (Int.fmod ((Int.ofNat i_2)) (25))) w_6_0 ∧
  0 ≤ 0 ∧
  0 < 1 ∧
  1 ≤ 1 ∧
  (25) ≠ 0 ∧
  (25) ≠ 0 ∧
  0 ≤ (Int.fmod ((Int.ofNat i_2)) (25)) ∧
  (Int.fmod ((Int.ofNat i_2)) (25)) < (1 + (Int.fmod ((Int.ofNat i_2)) (25))) ∧
  (1 + (Int.fmod ((Int.ofNat i_2)) (25))) ≤ 25 ∧
  MxxRuntime.sliceMatrix w_7_0 0 1 (Int.fmod ((Int.ofNat i_2)) (25)) (1 + (Int.fmod ((Int.ofNat i_2)) (25))) w_8_0 ∧
  0 ≤ w_4_0 ∧
  w_4_0 < 2 ∧
  2 = 2 ∧
  MxxRuntime.select w_4_0 [w_6_0, w_8_0] w_9_0 ∧
  MxxRuntime.gadgetDecomposeRuns backend 4096 25 w_9_0 w_10_0 ∧
  MxxRuntime.compactCenteredRebaseRuns 2048 w_10_0 w_11_0 ∧
  (2) ≠ 0 ∧
  MxxRuntime.hashSample (hashModel) ([114, 110, 115, 45, 98, 103, 103, 47, 114, 111, 111, 116, 45, 105, 110, 112, 117, 116, 47, 100, 105, 111, 50, 47, 108, 97, 98, 101, 108, 45, 48]) ([.bytes [109, 101, 109, 98, 101, 114], .integer w_2_0, .bytes [100, 111, 109, 97, 105, 110], .u64Le ((Int.fdiv ((Int.ofNat i_0)) (2))), .bytes [99, 111, 109, 112, 111, 110, 101, 110, 116], .u64Le (1)]) (w_1_0) w_13_0 ∧
  0 ≤ 0

def scope_643 (backend : MxxRuntime.BackendContext) (hashModel : MxxRuntime.HashModel) (params : Params) (i_0 : Nat) (_ : Nat) (i_2 : Nat) (inputs : ByteArray × Int × mxxMat1 × mxxMat1 × mxxMat1 × mxxMat1 × Unit) (outputs : mxxMat2 × mxxMat2 × Unit) : Prop :=
  let _params := params
  let _backend := backend
  let w_1_0 : ByteArray := inputs.1
  let w_2_0 : Int := inputs.2.1
  let w_5_0 : mxxMat1 := inputs.2.2.1
  let w_7_0 : mxxMat1 := inputs.2.2.2.1
  let w_14_0 : mxxMat1 := inputs.2.2.2.2.1
  let w_16_0 : mxxMat1 := inputs.2.2.2.2.2.1
  let w_0_0 : mxxMat2 := (MxxRuntime.unitRow ((Int.ofNat i_2)) : mxxMat2)
  ∃ (w_3_0 : mxxMat1),
    let w_4_0 : Int := (Int.fdiv ((Int.ofNat i_2)) (25))
    ∃ (w_6_0 : mxxMat3),
      ∃ (w_8_0 : mxxMat3),
        ∃ (w_9_0 : mxxMat3),
          ∃ (w_10_0 : mxxMat4),
            ∃ (w_11_0 : mxxMat4),
              let w_12_0 : mxxMat3 := MxxRuntime.matrixMul w_3_0 w_11_0
              ∃ (w_13_0 : mxxMat1),
                ∃ (w_15_0 : mxxMat3),
                  ∃ (w_17_0 : mxxMat3),
                    ∃ (w_18_0 : mxxMat3),
                      ∃ (w_19_0 : mxxMat4),
                        ∃ (w_20_0 : mxxMat4),
                          let w_21_0 : mxxMat3 := MxxRuntime.matrixMul w_13_0 w_20_0
                          let w_22_0 : mxxMat3 := MxxRuntime.matrixAdd w_12_0 w_21_0
                          ∃ (w_23_0 : mxxMat2),
                            ∃ (w_24_0 : mxxMat1),
                              let w_25_0 : mxxMat3 := MxxRuntime.matrixMul w_24_0 w_11_0
                              ∃ (w_26_0 : mxxMat1),
                                let w_27_0 : mxxMat3 := MxxRuntime.matrixMul w_26_0 w_20_0
                                let w_28_0 : mxxMat3 := MxxRuntime.matrixAdd w_25_0 w_27_0
                                ∃ (w_29_0 : mxxMat2),
                                  scope_643.constraints_0 backend hashModel i_0 i_2 w_1_0 w_2_0 w_5_0 w_7_0 w_3_0 w_4_0 w_6_0 w_8_0 w_9_0 w_10_0 w_11_0 w_13_0 ∧
    scope_643.constraints_1 backend hashModel i_0 i_2 w_1_0 w_2_0 w_14_0 w_16_0 w_0_0 w_4_0 w_15_0 w_17_0 w_18_0 w_19_0 w_20_0 w_22_0 w_23_0 w_24_0 w_26_0 w_28_0 w_29_0 outputs

abbrev scope_1312.constraints_0 (w_1_0 : Fin 50 → mxxMat2) (w_8_0 : Fin 50 → mxxMat2) (w_4_0 : Int) (w_5_0 : mxxMat2) (w_6_0 : mxxMat2) (w_9_0 : mxxMat2) (w_10_0 : mxxMat2) (outputs : mxxMat2 × mxxMat2 × Unit) : Prop :=
  0 ≤ w_4_0 ∧
  w_4_0 < 50 ∧
  MxxRuntime.familyGetDynamic w_1_0 w_4_0 w_5_0 ∧
  0 ≤ w_4_0 ∧
  w_4_0 < 50 ∧
  MxxRuntime.familyGetDynamic w_8_0 w_4_0 w_9_0 ∧
  outputs = (w_6_0, (w_10_0, ()))

def scope_1312 (backend : MxxRuntime.BackendContext) (_ : MxxRuntime.HashModel) (params : Params) (_ : Nat) (_ : Nat) (i_2 : Nat) (inputs : mxxMat2 × mxxMat2 × (Fin 50 → mxxMat2) × (Fin 50 → mxxMat2) × Unit) (outputs : mxxMat2 × mxxMat2 × Unit) : Prop :=
  let _params := params
  let _backend := backend
  let w_0_0 : mxxMat2 := inputs.1
  let w_7_0 : mxxMat2 := inputs.2.1
  let w_1_0 : Fin 50 → mxxMat2 := inputs.2.2.1
  let w_8_0 : Fin 50 → mxxMat2 := inputs.2.2.2.1
  let w_2_0 : Int := (Int.ofNat i_2)
  let w_3_0 : Int := 2
  let w_4_0 : Int := (w_2_0 + w_3_0)
  ∃ (w_5_0 : mxxMat2),
    let w_6_0 : mxxMat2 := MxxRuntime.matrixAdd w_0_0 w_5_0
    ∃ (w_9_0 : mxxMat2),
      let w_10_0 : mxxMat2 := MxxRuntime.matrixAdd w_7_0 w_9_0
      scope_1312.constraints_0 w_1_0 w_8_0 w_4_0 w_5_0 w_6_0 w_9_0 w_10_0 outputs

abbrev scope_644.constraints_3 (w_0_0 : mxxMat2) (w_18_0 : mxxMat4) (w_19_0 : mxxMat4) (w_21_0 : mxxMat3) (w_22_0 : mxxMat2) (w_27_0 : mxxMat3) (w_28_0 : mxxMat2) (outputs : mxxMat2 × mxxMat2 × Unit) : Prop :=
  MxxRuntime.compactCenteredRebaseRuns 2048 w_18_0 w_19_0 ∧
  MxxRuntime.tensorRuns w_0_0 w_21_0 w_22_0 ∧
  MxxRuntime.tensorRuns w_0_0 w_27_0 w_28_0 ∧
  outputs = (w_22_0, (w_28_0, ()))

abbrev scope_644.constraints_2 (backend : MxxRuntime.BackendContext) (i_2 : Nat) (w_13_0 : mxxMat1) (w_15_0 : mxxMat1) (w_2_0 : Int) (w_5_0 : mxxMat3) (w_6_0 : mxxMat1) (w_7_0 : mxxMat3) (w_8_0 : mxxMat3) (w_9_0 : mxxMat4) (w_10_0 : mxxMat4) (w_14_0 : mxxMat3) (w_16_0 : mxxMat3) (w_17_0 : mxxMat3) (w_18_0 : mxxMat4) : Prop :=
  (Int.fmod ((Int.ofNat i_2)) (25)) < (1 + (Int.fmod ((Int.ofNat i_2)) (25))) ∧
  (1 + (Int.fmod ((Int.ofNat i_2)) (25))) ≤ 25 ∧
  MxxRuntime.sliceMatrix w_6_0 0 1 (Int.fmod ((Int.ofNat i_2)) (25)) (1 + (Int.fmod ((Int.ofNat i_2)) (25))) w_7_0 ∧
  0 ≤ w_2_0 ∧
  w_2_0 < 2 ∧
  2 = 2 ∧
  MxxRuntime.select w_2_0 [w_5_0, w_7_0] w_8_0 ∧
  MxxRuntime.gadgetDecomposeRuns backend 4096 25 w_8_0 w_9_0 ∧
  MxxRuntime.compactCenteredRebaseRuns 2048 w_9_0 w_10_0 ∧
  0 ≤ 0 ∧
  0 < 1 ∧
  1 ≤ 1 ∧
  (25) ≠ 0 ∧
  (25) ≠ 0 ∧
  0 ≤ (Int.fmod ((Int.ofNat i_2)) (25)) ∧
  (Int.fmod ((Int.ofNat i_2)) (25)) < (1 + (Int.fmod ((Int.ofNat i_2)) (25))) ∧
  (1 + (Int.fmod ((Int.ofNat i_2)) (25))) ≤ 25 ∧
  MxxRuntime.sliceMatrix w_13_0 0 1 (Int.fmod ((Int.ofNat i_2)) (25)) (1 + (Int.fmod ((Int.ofNat i_2)) (25))) w_14_0 ∧
  0 ≤ 0 ∧
  0 < 1 ∧
  1 ≤ 1 ∧
  (25) ≠ 0 ∧
  (25) ≠ 0 ∧
  0 ≤ (Int.fmod ((Int.ofNat i_2)) (25)) ∧
  (Int.fmod ((Int.ofNat i_2)) (25)) < (1 + (Int.fmod ((Int.ofNat i_2)) (25))) ∧
  (1 + (Int.fmod ((Int.ofNat i_2)) (25))) ≤ 25 ∧
  MxxRuntime.sliceMatrix w_15_0 0 1 (Int.fmod ((Int.ofNat i_2)) (25)) (1 + (Int.fmod ((Int.ofNat i_2)) (25))) w_16_0 ∧
  0 ≤ w_2_0 ∧
  w_2_0 < 2 ∧
  2 = 2 ∧
  MxxRuntime.select w_2_0 [w_14_0, w_16_0] w_17_0 ∧
  MxxRuntime.gadgetDecomposeRuns backend 4096 25 w_17_0 w_18_0

abbrev scope_644.constraints_1 (hashModel : MxxRuntime.HashModel) (i_0 : Nat) (i_1 : Nat) (i_2 : Nat) (w_3_0 : ByteArray) (w_4_0 : mxxMat1) (w_5_0 : mxxMat3) (w_6_0 : mxxMat1) : Prop :=
  (Int.fmod ((Int.ofNat i_2)) (25)) < (1 + (Int.fmod ((Int.ofNat i_2)) (25))) ∧
  (1 + (Int.fmod ((Int.ofNat i_2)) (25))) ≤ 25 ∧
  MxxRuntime.sliceMatrix w_4_0 0 1 (Int.fmod ((Int.ofNat i_2)) (25)) (1 + (Int.fmod ((Int.ofNat i_2)) (25))) w_5_0 ∧
  (5500) ≠ 0 ∧
  (5500) ≠ 0 ∧
  (5) ≠ 0 ∧
  (25) ≠ 0 ∧
  (5500) ≠ 0 ∧
  (5) ≠ 0 ∧
  (5500) ≠ 0 ∧
  (5) ≠ 0 ∧
  (25) ≠ 0 ∧
  (44000) ≠ 0 ∧
  (5500) ≠ 0 ∧
  (5500) ≠ 0 ∧
  (5) ≠ 0 ∧
  (25) ≠ 0 ∧
  (5500) ≠ 0 ∧
  (5) ≠ 0 ∧
  (5500) ≠ 0 ∧
  (5) ≠ 0 ∧
  (25) ≠ 0 ∧
  (44000) ≠ 0 ∧
  (2) ≠ 0 ∧
  (2) ≠ 0 ∧
  MxxRuntime.hashSample (hashModel) ([114, 110, 115, 45, 98, 103, 103, 47, 114, 104, 115, 47, 82, 104, 115, 73, 100, 40, 54, 41, 47, 49, 47, 50]) ([.bytes [112, 97, 114, 97, 109, 101, 116, 101, 114, 115], .decimal (mxxNat4), .bytes [112, 114, 111, 103, 114, 97, 109], .decimal (mxxNat6), .bytes [109, 101, 109, 98, 101, 114], .integer (((2 * (Int.fdiv (((((5000 * (Int.fdiv (44000) (5500))) + ((125 * (Int.fdiv (44000) (5500))) * (Int.fdiv ((Int.fdiv ((Int.ofNat i_1)) (5))) (25)))) + ((25 * (Int.fdiv (44000) (5500))) * (Int.fmod ((Int.ofNat i_1)) (5)))) + ((Int.fdiv (44000) (5500)) * (Int.fmod ((Int.fdiv ((Int.ofNat i_1)) (5))) (25))))) (44000))) + (2 * (Int.fmod (((((5000 * (Int.fdiv (44000) (5500))) + ((125 * (Int.fdiv (44000) (5500))) * (Int.fdiv ((Int.fdiv ((Int.ofNat i_1)) (5))) (25)))) + ((25 * (Int.fdiv (44000) (5500))) * (Int.fmod ((Int.ofNat i_1)) (5)))) + ((Int.fdiv (44000) (5500)) * (Int.fmod ((Int.fdiv ((Int.ofNat i_1)) (5))) (25))))) (44000))))), .bytes [100, 111, 109, 97, 105, 110], .u64Le ((Int.fdiv ((Int.ofNat i_0)) (2))), .u64Le ((Int.fmod ((Int.ofNat i_0)) (2))), .bytes [99, 111, 109, 112, 111, 110, 101, 110, 116], .u64Le (1)]) (w_3_0) w_6_0 ∧
  0 ≤ 0 ∧
  0 < 1 ∧
  1 ≤ 1 ∧
  (25) ≠ 0 ∧
  (25) ≠ 0 ∧
  0 ≤ (Int.fmod ((Int.ofNat i_2)) (25))

abbrev scope_644.constraints_0 (hashModel : MxxRuntime.HashModel) (i_0 : Nat) (i_1 : Nat) (i_2 : Nat) (w_3_0 : ByteArray) (w_4_0 : mxxMat1) : Prop :=
  0 ≤ ((Int.ofNat i_2)) ∧
  ((Int.ofNat i_2)) < 50 ∧
  (25) ≠ 0 ∧
  (5500) ≠ 0 ∧
  (5500) ≠ 0 ∧
  (5) ≠ 0 ∧
  (25) ≠ 0 ∧
  (5500) ≠ 0 ∧
  (5) ≠ 0 ∧
  (5500) ≠ 0 ∧
  (5) ≠ 0 ∧
  (25) ≠ 0 ∧
  (44000) ≠ 0 ∧
  (5500) ≠ 0 ∧
  (5500) ≠ 0 ∧
  (5) ≠ 0 ∧
  (25) ≠ 0 ∧
  (5500) ≠ 0 ∧
  (5) ≠ 0 ∧
  (5500) ≠ 0 ∧
  (5) ≠ 0 ∧
  (25) ≠ 0 ∧
  (44000) ≠ 0 ∧
  (2) ≠ 0 ∧
  (2) ≠ 0 ∧
  MxxRuntime.hashSample (hashModel) ([114, 110, 115, 45, 98, 103, 103, 47, 114, 104, 115, 47, 82, 104, 115, 73, 100, 40, 54, 41, 47, 49, 47, 50]) ([.bytes [112, 97, 114, 97, 109, 101, 116, 101, 114, 115], .decimal (mxxNat4), .bytes [112, 114, 111, 103, 114, 97, 109], .decimal (mxxNat6), .bytes [109, 101, 109, 98, 101, 114], .integer (((2 * (Int.fdiv (((((5000 * (Int.fdiv (44000) (5500))) + ((125 * (Int.fdiv (44000) (5500))) * (Int.fdiv ((Int.fdiv ((Int.ofNat i_1)) (5))) (25)))) + ((25 * (Int.fdiv (44000) (5500))) * (Int.fmod ((Int.ofNat i_1)) (5)))) + ((Int.fdiv (44000) (5500)) * (Int.fmod ((Int.fdiv ((Int.ofNat i_1)) (5))) (25))))) (44000))) + (2 * (Int.fmod (((((5000 * (Int.fdiv (44000) (5500))) + ((125 * (Int.fdiv (44000) (5500))) * (Int.fdiv ((Int.fdiv ((Int.ofNat i_1)) (5))) (25)))) + ((25 * (Int.fdiv (44000) (5500))) * (Int.fmod ((Int.ofNat i_1)) (5)))) + ((Int.fdiv (44000) (5500)) * (Int.fmod ((Int.fdiv ((Int.ofNat i_1)) (5))) (25))))) (44000))))), .bytes [100, 111, 109, 97, 105, 110], .u64Le ((Int.fdiv ((Int.ofNat i_0)) (2))), .u64Le ((Int.fmod ((Int.ofNat i_0)) (2))), .bytes [99, 111, 109, 112, 111, 110, 101, 110, 116], .u64Le (0)]) (w_3_0) w_4_0 ∧
  0 ≤ 0 ∧
  0 < 1 ∧
  1 ≤ 1 ∧
  (25) ≠ 0 ∧
  (25) ≠ 0 ∧
  0 ≤ (Int.fmod ((Int.ofNat i_2)) (25))

def scope_644 (backend : MxxRuntime.BackendContext) (hashModel : MxxRuntime.HashModel) (params : Params) (i_0 : Nat) (i_1 : Nat) (i_2 : Nat) (inputs : mxxMat1 × ByteArray × mxxMat1 × mxxMat1 × mxxMat1 × mxxMat1 × mxxMat1 × Unit) (outputs : mxxMat2 × mxxMat2 × Unit) : Prop :=
  let _params := params
  let _backend := backend
  let w_1_0 : mxxMat1 := inputs.1
  let w_3_0 : ByteArray := inputs.2.1
  let w_12_0 : mxxMat1 := inputs.2.2.1
  let w_13_0 : mxxMat1 := inputs.2.2.2.1
  let w_15_0 : mxxMat1 := inputs.2.2.2.2.1
  let w_23_0 : mxxMat1 := inputs.2.2.2.2.2.1
  let w_25_0 : mxxMat1 := inputs.2.2.2.2.2.2.1
  let w_0_0 : mxxMat2 := (MxxRuntime.unitRow ((Int.ofNat i_2)) : mxxMat2)
  let w_2_0 : Int := (Int.fdiv ((Int.ofNat i_2)) (25))
  ∃ (w_4_0 : mxxMat1),
    ∃ (w_5_0 : mxxMat3),
      ∃ (w_6_0 : mxxMat1),
        ∃ (w_7_0 : mxxMat3),
          ∃ (w_8_0 : mxxMat3),
            ∃ (w_9_0 : mxxMat4),
              ∃ (w_10_0 : mxxMat4),
                let w_11_0 : mxxMat3 := MxxRuntime.matrixMul w_1_0 w_10_0
                ∃ (w_14_0 : mxxMat3),
                  ∃ (w_16_0 : mxxMat3),
                    ∃ (w_17_0 : mxxMat3),
                      ∃ (w_18_0 : mxxMat4),
                        ∃ (w_19_0 : mxxMat4),
                          let w_20_0 : mxxMat3 := MxxRuntime.matrixMul w_12_0 w_19_0
                          let w_21_0 : mxxMat3 := MxxRuntime.matrixAdd w_11_0 w_20_0
                          ∃ (w_22_0 : mxxMat2),
                            let w_24_0 : mxxMat3 := MxxRuntime.matrixMul w_23_0 w_10_0
                            let w_26_0 : mxxMat3 := MxxRuntime.matrixMul w_25_0 w_19_0
                            let w_27_0 : mxxMat3 := MxxRuntime.matrixAdd w_24_0 w_26_0
                            ∃ (w_28_0 : mxxMat2),
                              scope_644.constraints_0 hashModel i_0 i_1 i_2 w_3_0 w_4_0 ∧
    scope_644.constraints_1 hashModel i_0 i_1 i_2 w_3_0 w_4_0 w_5_0 w_6_0 ∧
    scope_644.constraints_2 backend i_2 w_13_0 w_15_0 w_2_0 w_5_0 w_6_0 w_7_0 w_8_0 w_9_0 w_10_0 w_14_0 w_16_0 w_17_0 w_18_0 ∧
    scope_644.constraints_3 w_0_0 w_18_0 w_19_0 w_21_0 w_22_0 w_27_0 w_28_0 outputs

abbrev scope_1313.constraints_0 (w_1_0 : Fin 50 → mxxMat2) (w_8_0 : Fin 50 → mxxMat2) (w_4_0 : Int) (w_5_0 : mxxMat2) (w_6_0 : mxxMat2) (w_9_0 : mxxMat2) (w_10_0 : mxxMat2) (outputs : mxxMat2 × mxxMat2 × Unit) : Prop :=
  0 ≤ w_4_0 ∧
  w_4_0 < 50 ∧
  MxxRuntime.familyGetDynamic w_1_0 w_4_0 w_5_0 ∧
  0 ≤ w_4_0 ∧
  w_4_0 < 50 ∧
  MxxRuntime.familyGetDynamic w_8_0 w_4_0 w_9_0 ∧
  outputs = (w_6_0, (w_10_0, ()))

def scope_1313 (backend : MxxRuntime.BackendContext) (_ : MxxRuntime.HashModel) (params : Params) (_ : Nat) (_ : Nat) (i_2 : Nat) (inputs : mxxMat2 × mxxMat2 × (Fin 50 → mxxMat2) × (Fin 50 → mxxMat2) × Unit) (outputs : mxxMat2 × mxxMat2 × Unit) : Prop :=
  let _params := params
  let _backend := backend
  let w_0_0 : mxxMat2 := inputs.1
  let w_7_0 : mxxMat2 := inputs.2.1
  let w_1_0 : Fin 50 → mxxMat2 := inputs.2.2.1
  let w_8_0 : Fin 50 → mxxMat2 := inputs.2.2.2.1
  let w_2_0 : Int := (Int.ofNat i_2)
  let w_3_0 : Int := 2
  let w_4_0 : Int := (w_2_0 + w_3_0)
  ∃ (w_5_0 : mxxMat2),
    let w_6_0 : mxxMat2 := MxxRuntime.matrixAdd w_0_0 w_5_0
    ∃ (w_9_0 : mxxMat2),
      let w_10_0 : mxxMat2 := MxxRuntime.matrixAdd w_7_0 w_9_0
      scope_1313.constraints_0 w_1_0 w_8_0 w_4_0 w_5_0 w_6_0 w_9_0 w_10_0 outputs

abbrev scope_819.constraints_1 (backend : MxxRuntime.BackendContext) (hashModel : MxxRuntime.HashModel) (i_0 : Nat) (i_3 : Nat) (w_1_0 : ByteArray) (w_2_0 : Int) (w_14_0 : mxxMat1) (w_16_0 : mxxMat1) (w_0_0 : mxxMat2) (w_4_0 : Int) (w_15_0 : mxxMat3) (w_17_0 : mxxMat3) (w_18_0 : mxxMat3) (w_19_0 : mxxMat4) (w_20_0 : mxxMat4) (w_22_0 : mxxMat3) (w_23_0 : mxxMat2) (w_24_0 : mxxMat1) (w_26_0 : mxxMat1) (w_28_0 : mxxMat3) (w_29_0 : mxxMat2) (outputs : mxxMat2 × mxxMat2 × Unit) : Prop :=
  0 < 1 ∧
  1 ≤ 1 ∧
  (25) ≠ 0 ∧
  (25) ≠ 0 ∧
  0 ≤ (Int.fmod ((Int.ofNat i_3)) (25)) ∧
  (Int.fmod ((Int.ofNat i_3)) (25)) < (1 + (Int.fmod ((Int.ofNat i_3)) (25))) ∧
  (1 + (Int.fmod ((Int.ofNat i_3)) (25))) ≤ 25 ∧
  MxxRuntime.sliceMatrix w_14_0 0 1 (Int.fmod ((Int.ofNat i_3)) (25)) (1 + (Int.fmod ((Int.ofNat i_3)) (25))) w_15_0 ∧
  0 ≤ 0 ∧
  0 < 1 ∧
  1 ≤ 1 ∧
  (25) ≠ 0 ∧
  (25) ≠ 0 ∧
  0 ≤ (Int.fmod ((Int.ofNat i_3)) (25)) ∧
  (Int.fmod ((Int.ofNat i_3)) (25)) < (1 + (Int.fmod ((Int.ofNat i_3)) (25))) ∧
  (1 + (Int.fmod ((Int.ofNat i_3)) (25))) ≤ 25 ∧
  MxxRuntime.sliceMatrix w_16_0 0 1 (Int.fmod ((Int.ofNat i_3)) (25)) (1 + (Int.fmod ((Int.ofNat i_3)) (25))) w_17_0 ∧
  0 ≤ w_4_0 ∧
  w_4_0 < 2 ∧
  2 = 2 ∧
  MxxRuntime.select w_4_0 [w_15_0, w_17_0] w_18_0 ∧
  MxxRuntime.gadgetDecomposeRuns backend 4096 25 w_18_0 w_19_0 ∧
  MxxRuntime.compactCenteredRebaseRuns 2048 w_19_0 w_20_0 ∧
  MxxRuntime.tensorRuns w_0_0 w_22_0 w_23_0 ∧
  (2) ≠ 0 ∧
  MxxRuntime.hashSample (hashModel) ([114, 110, 115, 45, 98, 103, 103, 47, 114, 111, 111, 116, 45, 105, 110, 112, 117, 116, 47, 100, 105, 111, 50, 47, 108, 97, 98, 101, 108, 45, 48]) ([.bytes [109, 101, 109, 98, 101, 114], .integer w_2_0, .bytes [100, 111, 109, 97, 105, 110], .u64Le ((Int.fdiv ((Int.ofNat i_0)) (2))), .bytes [99, 111, 109, 112, 111, 110, 101, 110, 116], .u64Le (2)]) (w_1_0) w_24_0 ∧
  (2) ≠ 0 ∧
  MxxRuntime.hashSample (hashModel) ([114, 110, 115, 45, 98, 103, 103, 47, 114, 111, 111, 116, 45, 105, 110, 112, 117, 116, 47, 100, 105, 111, 50, 47, 108, 97, 98, 101, 108, 45, 48]) ([.bytes [109, 101, 109, 98, 101, 114], .integer w_2_0, .bytes [100, 111, 109, 97, 105, 110], .u64Le ((Int.fdiv ((Int.ofNat i_0)) (2))), .bytes [99, 111, 109, 112, 111, 110, 101, 110, 116], .u64Le (3)]) (w_1_0) w_26_0 ∧
  MxxRuntime.tensorRuns w_0_0 w_28_0 w_29_0 ∧
  outputs = (w_23_0, (w_29_0, ()))

abbrev scope_819.constraints_0 (backend : MxxRuntime.BackendContext) (hashModel : MxxRuntime.HashModel) (i_0 : Nat) (i_3 : Nat) (w_1_0 : ByteArray) (w_2_0 : Int) (w_5_0 : mxxMat1) (w_7_0 : mxxMat1) (w_3_0 : mxxMat1) (w_4_0 : Int) (w_6_0 : mxxMat3) (w_8_0 : mxxMat3) (w_9_0 : mxxMat3) (w_10_0 : mxxMat4) (w_11_0 : mxxMat4) (w_13_0 : mxxMat1) : Prop :=
  0 ≤ ((Int.ofNat i_3)) ∧
  ((Int.ofNat i_3)) < 50 ∧
  (2) ≠ 0 ∧
  MxxRuntime.hashSample (hashModel) ([114, 110, 115, 45, 98, 103, 103, 47, 114, 111, 111, 116, 45, 105, 110, 112, 117, 116, 47, 100, 105, 111, 50, 47, 108, 97, 98, 101, 108, 45, 48]) ([.bytes [109, 101, 109, 98, 101, 114], .integer w_2_0, .bytes [100, 111, 109, 97, 105, 110], .u64Le ((Int.fdiv ((Int.ofNat i_0)) (2))), .bytes [99, 111, 109, 112, 111, 110, 101, 110, 116], .u64Le (0)]) (w_1_0) w_3_0 ∧
  (25) ≠ 0 ∧
  0 ≤ 0 ∧
  0 < 1 ∧
  1 ≤ 1 ∧
  (25) ≠ 0 ∧
  (25) ≠ 0 ∧
  0 ≤ (Int.fmod ((Int.ofNat i_3)) (25)) ∧
  (Int.fmod ((Int.ofNat i_3)) (25)) < (1 + (Int.fmod ((Int.ofNat i_3)) (25))) ∧
  (1 + (Int.fmod ((Int.ofNat i_3)) (25))) ≤ 25 ∧
  MxxRuntime.sliceMatrix w_5_0 0 1 (Int.fmod ((Int.ofNat i_3)) (25)) (1 + (Int.fmod ((Int.ofNat i_3)) (25))) w_6_0 ∧
  0 ≤ 0 ∧
  0 < 1 ∧
  1 ≤ 1 ∧
  (25) ≠ 0 ∧
  (25) ≠ 0 ∧
  0 ≤ (Int.fmod ((Int.ofNat i_3)) (25)) ∧
  (Int.fmod ((Int.ofNat i_3)) (25)) < (1 + (Int.fmod ((Int.ofNat i_3)) (25))) ∧
  (1 + (Int.fmod ((Int.ofNat i_3)) (25))) ≤ 25 ∧
  MxxRuntime.sliceMatrix w_7_0 0 1 (Int.fmod ((Int.ofNat i_3)) (25)) (1 + (Int.fmod ((Int.ofNat i_3)) (25))) w_8_0 ∧
  0 ≤ w_4_0 ∧
  w_4_0 < 2 ∧
  2 = 2 ∧
  MxxRuntime.select w_4_0 [w_6_0, w_8_0] w_9_0 ∧
  MxxRuntime.gadgetDecomposeRuns backend 4096 25 w_9_0 w_10_0 ∧
  MxxRuntime.compactCenteredRebaseRuns 2048 w_10_0 w_11_0 ∧
  (2) ≠ 0 ∧
  MxxRuntime.hashSample (hashModel) ([114, 110, 115, 45, 98, 103, 103, 47, 114, 111, 111, 116, 45, 105, 110, 112, 117, 116, 47, 100, 105, 111, 50, 47, 108, 97, 98, 101, 108, 45, 48]) ([.bytes [109, 101, 109, 98, 101, 114], .integer w_2_0, .bytes [100, 111, 109, 97, 105, 110], .u64Le ((Int.fdiv ((Int.ofNat i_0)) (2))), .bytes [99, 111, 109, 112, 111, 110, 101, 110, 116], .u64Le (1)]) (w_1_0) w_13_0 ∧
  0 ≤ 0

def scope_819 (backend : MxxRuntime.BackendContext) (hashModel : MxxRuntime.HashModel) (params : Params) (i_0 : Nat) (_ : Nat) (_ : Nat) (i_3 : Nat) (inputs : ByteArray × Int × mxxMat1 × mxxMat1 × mxxMat1 × mxxMat1 × Unit) (outputs : mxxMat2 × mxxMat2 × Unit) : Prop :=
  let _params := params
  let _backend := backend
  let w_1_0 : ByteArray := inputs.1
  let w_2_0 : Int := inputs.2.1
  let w_5_0 : mxxMat1 := inputs.2.2.1
  let w_7_0 : mxxMat1 := inputs.2.2.2.1
  let w_14_0 : mxxMat1 := inputs.2.2.2.2.1
  let w_16_0 : mxxMat1 := inputs.2.2.2.2.2.1
  let w_0_0 : mxxMat2 := (MxxRuntime.unitRow ((Int.ofNat i_3)) : mxxMat2)
  ∃ (w_3_0 : mxxMat1),
    let w_4_0 : Int := (Int.fdiv ((Int.ofNat i_3)) (25))
    ∃ (w_6_0 : mxxMat3),
      ∃ (w_8_0 : mxxMat3),
        ∃ (w_9_0 : mxxMat3),
          ∃ (w_10_0 : mxxMat4),
            ∃ (w_11_0 : mxxMat4),
              let w_12_0 : mxxMat3 := MxxRuntime.matrixMul w_3_0 w_11_0
              ∃ (w_13_0 : mxxMat1),
                ∃ (w_15_0 : mxxMat3),
                  ∃ (w_17_0 : mxxMat3),
                    ∃ (w_18_0 : mxxMat3),
                      ∃ (w_19_0 : mxxMat4),
                        ∃ (w_20_0 : mxxMat4),
                          let w_21_0 : mxxMat3 := MxxRuntime.matrixMul w_13_0 w_20_0
                          let w_22_0 : mxxMat3 := MxxRuntime.matrixAdd w_12_0 w_21_0
                          ∃ (w_23_0 : mxxMat2),
                            ∃ (w_24_0 : mxxMat1),
                              let w_25_0 : mxxMat3 := MxxRuntime.matrixMul w_24_0 w_11_0
                              ∃ (w_26_0 : mxxMat1),
                                let w_27_0 : mxxMat3 := MxxRuntime.matrixMul w_26_0 w_20_0
                                let w_28_0 : mxxMat3 := MxxRuntime.matrixAdd w_25_0 w_27_0
                                ∃ (w_29_0 : mxxMat2),
                                  scope_819.constraints_0 backend hashModel i_0 i_3 w_1_0 w_2_0 w_5_0 w_7_0 w_3_0 w_4_0 w_6_0 w_8_0 w_9_0 w_10_0 w_11_0 w_13_0 ∧
    scope_819.constraints_1 backend hashModel i_0 i_3 w_1_0 w_2_0 w_14_0 w_16_0 w_0_0 w_4_0 w_15_0 w_17_0 w_18_0 w_19_0 w_20_0 w_22_0 w_23_0 w_24_0 w_26_0 w_28_0 w_29_0 outputs

abbrev scope_1544.constraints_0 (w_1_0 : Fin 50 → mxxMat2) (w_8_0 : Fin 50 → mxxMat2) (w_4_0 : Int) (w_5_0 : mxxMat2) (w_6_0 : mxxMat2) (w_9_0 : mxxMat2) (w_10_0 : mxxMat2) (outputs : mxxMat2 × mxxMat2 × Unit) : Prop :=
  0 ≤ w_4_0 ∧
  w_4_0 < 50 ∧
  MxxRuntime.familyGetDynamic w_1_0 w_4_0 w_5_0 ∧
  0 ≤ w_4_0 ∧
  w_4_0 < 50 ∧
  MxxRuntime.familyGetDynamic w_8_0 w_4_0 w_9_0 ∧
  outputs = (w_6_0, (w_10_0, ()))

def scope_1544 (backend : MxxRuntime.BackendContext) (_ : MxxRuntime.HashModel) (params : Params) (_ : Nat) (_ : Nat) (_ : Nat) (i_3 : Nat) (inputs : mxxMat2 × mxxMat2 × (Fin 50 → mxxMat2) × (Fin 50 → mxxMat2) × Unit) (outputs : mxxMat2 × mxxMat2 × Unit) : Prop :=
  let _params := params
  let _backend := backend
  let w_0_0 : mxxMat2 := inputs.1
  let w_7_0 : mxxMat2 := inputs.2.1
  let w_1_0 : Fin 50 → mxxMat2 := inputs.2.2.1
  let w_8_0 : Fin 50 → mxxMat2 := inputs.2.2.2.1
  let w_2_0 : Int := (Int.ofNat i_3)
  let w_3_0 : Int := 2
  let w_4_0 : Int := (w_2_0 + w_3_0)
  ∃ (w_5_0 : mxxMat2),
    let w_6_0 : mxxMat2 := MxxRuntime.matrixAdd w_0_0 w_5_0
    ∃ (w_9_0 : mxxMat2),
      let w_10_0 : mxxMat2 := MxxRuntime.matrixAdd w_7_0 w_9_0
      scope_1544.constraints_0 w_1_0 w_8_0 w_4_0 w_5_0 w_6_0 w_9_0 w_10_0 outputs

abbrev scope_820.constraints_3 (w_0_0 : mxxMat2) (w_18_0 : mxxMat4) (w_19_0 : mxxMat4) (w_21_0 : mxxMat3) (w_22_0 : mxxMat2) (w_27_0 : mxxMat3) (w_28_0 : mxxMat2) (outputs : mxxMat2 × mxxMat2 × Unit) : Prop :=
  MxxRuntime.compactCenteredRebaseRuns 2048 w_18_0 w_19_0 ∧
  MxxRuntime.tensorRuns w_0_0 w_21_0 w_22_0 ∧
  MxxRuntime.tensorRuns w_0_0 w_27_0 w_28_0 ∧
  outputs = (w_22_0, (w_28_0, ()))

abbrev scope_820.constraints_2 (backend : MxxRuntime.BackendContext) (i_3 : Nat) (w_13_0 : mxxMat1) (w_15_0 : mxxMat1) (w_2_0 : Int) (w_5_0 : mxxMat3) (w_6_0 : mxxMat1) (w_7_0 : mxxMat3) (w_8_0 : mxxMat3) (w_9_0 : mxxMat4) (w_10_0 : mxxMat4) (w_14_0 : mxxMat3) (w_16_0 : mxxMat3) (w_17_0 : mxxMat3) (w_18_0 : mxxMat4) : Prop :=
  (Int.fmod ((Int.ofNat i_3)) (25)) < (1 + (Int.fmod ((Int.ofNat i_3)) (25))) ∧
  (1 + (Int.fmod ((Int.ofNat i_3)) (25))) ≤ 25 ∧
  MxxRuntime.sliceMatrix w_6_0 0 1 (Int.fmod ((Int.ofNat i_3)) (25)) (1 + (Int.fmod ((Int.ofNat i_3)) (25))) w_7_0 ∧
  0 ≤ w_2_0 ∧
  w_2_0 < 2 ∧
  2 = 2 ∧
  MxxRuntime.select w_2_0 [w_5_0, w_7_0] w_8_0 ∧
  MxxRuntime.gadgetDecomposeRuns backend 4096 25 w_8_0 w_9_0 ∧
  MxxRuntime.compactCenteredRebaseRuns 2048 w_9_0 w_10_0 ∧
  0 ≤ 0 ∧
  0 < 1 ∧
  1 ≤ 1 ∧
  (25) ≠ 0 ∧
  (25) ≠ 0 ∧
  0 ≤ (Int.fmod ((Int.ofNat i_3)) (25)) ∧
  (Int.fmod ((Int.ofNat i_3)) (25)) < (1 + (Int.fmod ((Int.ofNat i_3)) (25))) ∧
  (1 + (Int.fmod ((Int.ofNat i_3)) (25))) ≤ 25 ∧
  MxxRuntime.sliceMatrix w_13_0 0 1 (Int.fmod ((Int.ofNat i_3)) (25)) (1 + (Int.fmod ((Int.ofNat i_3)) (25))) w_14_0 ∧
  0 ≤ 0 ∧
  0 < 1 ∧
  1 ≤ 1 ∧
  (25) ≠ 0 ∧
  (25) ≠ 0 ∧
  0 ≤ (Int.fmod ((Int.ofNat i_3)) (25)) ∧
  (Int.fmod ((Int.ofNat i_3)) (25)) < (1 + (Int.fmod ((Int.ofNat i_3)) (25))) ∧
  (1 + (Int.fmod ((Int.ofNat i_3)) (25))) ≤ 25 ∧
  MxxRuntime.sliceMatrix w_15_0 0 1 (Int.fmod ((Int.ofNat i_3)) (25)) (1 + (Int.fmod ((Int.ofNat i_3)) (25))) w_16_0 ∧
  0 ≤ w_2_0 ∧
  w_2_0 < 2 ∧
  2 = 2 ∧
  MxxRuntime.select w_2_0 [w_14_0, w_16_0] w_17_0 ∧
  MxxRuntime.gadgetDecomposeRuns backend 4096 25 w_17_0 w_18_0

abbrev scope_820.constraints_1 (hashModel : MxxRuntime.HashModel) (i_0 : Nat) (i_1 : Nat) (i_2 : Nat) (i_3 : Nat) (w_3_0 : ByteArray) (w_4_0 : mxxMat1) (w_5_0 : mxxMat3) (w_6_0 : mxxMat1) : Prop :=
  (Int.fmod ((Int.ofNat i_3)) (25)) < (1 + (Int.fmod ((Int.ofNat i_3)) (25))) ∧
  (1 + (Int.fmod ((Int.ofNat i_3)) (25))) ≤ 25 ∧
  MxxRuntime.sliceMatrix w_4_0 0 1 (Int.fmod ((Int.ofNat i_3)) (25)) (1 + (Int.fmod ((Int.ofNat i_3)) (25))) w_5_0 ∧
  (5500) ≠ 0 ∧
  (5500) ≠ 0 ∧
  (5) ≠ 0 ∧
  (25) ≠ 0 ∧
  (5500) ≠ 0 ∧
  (5) ≠ 0 ∧
  (5500) ≠ 0 ∧
  (5) ≠ 0 ∧
  (25) ≠ 0 ∧
  (44000) ≠ 0 ∧
  (5500) ≠ 0 ∧
  (5500) ≠ 0 ∧
  (5) ≠ 0 ∧
  (25) ≠ 0 ∧
  (5500) ≠ 0 ∧
  (5) ≠ 0 ∧
  (5500) ≠ 0 ∧
  (5) ≠ 0 ∧
  (25) ≠ 0 ∧
  (44000) ≠ 0 ∧
  (2) ≠ 0 ∧
  (2) ≠ 0 ∧
  MxxRuntime.hashSample (hashModel) ([114, 110, 115, 45, 98, 103, 103, 47, 114, 104, 115, 47, 82, 104, 115, 73, 100, 40, 54, 41, 47, 49, 47, 50]) ([.bytes [112, 97, 114, 97, 109, 101, 116, 101, 114, 115], .decimal (mxxNat4), .bytes [112, 114, 111, 103, 114, 97, 109], .decimal (mxxNat6), .bytes [109, 101, 109, 98, 101, 114], .integer ((((1 + (Int.ofNat i_2)) + (2 * (Int.fdiv (((((5000 * (Int.fdiv (44000) (5500))) + ((125 * (Int.fdiv (44000) (5500))) * (Int.fdiv ((Int.fdiv ((Int.ofNat i_1)) (5))) (25)))) + ((25 * (Int.fdiv (44000) (5500))) * (Int.fmod ((Int.ofNat i_1)) (5)))) + ((Int.fdiv (44000) (5500)) * (Int.fmod ((Int.fdiv ((Int.ofNat i_1)) (5))) (25))))) (44000)))) + (2 * (Int.fmod (((((5000 * (Int.fdiv (44000) (5500))) + ((125 * (Int.fdiv (44000) (5500))) * (Int.fdiv ((Int.fdiv ((Int.ofNat i_1)) (5))) (25)))) + ((25 * (Int.fdiv (44000) (5500))) * (Int.fmod ((Int.ofNat i_1)) (5)))) + ((Int.fdiv (44000) (5500)) * (Int.fmod ((Int.fdiv ((Int.ofNat i_1)) (5))) (25))))) (44000))))), .bytes [100, 111, 109, 97, 105, 110], .u64Le ((Int.fdiv ((Int.ofNat i_0)) (2))), .u64Le ((Int.fmod ((Int.ofNat i_0)) (2))), .bytes [99, 111, 109, 112, 111, 110, 101, 110, 116], .u64Le (1)]) (w_3_0) w_6_0 ∧
  0 ≤ 0 ∧
  0 < 1 ∧
  1 ≤ 1 ∧
  (25) ≠ 0 ∧
  (25) ≠ 0 ∧
  0 ≤ (Int.fmod ((Int.ofNat i_3)) (25))

abbrev scope_820.constraints_0 (hashModel : MxxRuntime.HashModel) (i_0 : Nat) (i_1 : Nat) (i_2 : Nat) (i_3 : Nat) (w_3_0 : ByteArray) (w_4_0 : mxxMat1) : Prop :=
  0 ≤ ((Int.ofNat i_3)) ∧
  ((Int.ofNat i_3)) < 50 ∧
  (25) ≠ 0 ∧
  (5500) ≠ 0 ∧
  (5500) ≠ 0 ∧
  (5) ≠ 0 ∧
  (25) ≠ 0 ∧
  (5500) ≠ 0 ∧
  (5) ≠ 0 ∧
  (5500) ≠ 0 ∧
  (5) ≠ 0 ∧
  (25) ≠ 0 ∧
  (44000) ≠ 0 ∧
  (5500) ≠ 0 ∧
  (5500) ≠ 0 ∧
  (5) ≠ 0 ∧
  (25) ≠ 0 ∧
  (5500) ≠ 0 ∧
  (5) ≠ 0 ∧
  (5500) ≠ 0 ∧
  (5) ≠ 0 ∧
  (25) ≠ 0 ∧
  (44000) ≠ 0 ∧
  (2) ≠ 0 ∧
  (2) ≠ 0 ∧
  MxxRuntime.hashSample (hashModel) ([114, 110, 115, 45, 98, 103, 103, 47, 114, 104, 115, 47, 82, 104, 115, 73, 100, 40, 54, 41, 47, 49, 47, 50]) ([.bytes [112, 97, 114, 97, 109, 101, 116, 101, 114, 115], .decimal (mxxNat4), .bytes [112, 114, 111, 103, 114, 97, 109], .decimal (mxxNat6), .bytes [109, 101, 109, 98, 101, 114], .integer ((((1 + (Int.ofNat i_2)) + (2 * (Int.fdiv (((((5000 * (Int.fdiv (44000) (5500))) + ((125 * (Int.fdiv (44000) (5500))) * (Int.fdiv ((Int.fdiv ((Int.ofNat i_1)) (5))) (25)))) + ((25 * (Int.fdiv (44000) (5500))) * (Int.fmod ((Int.ofNat i_1)) (5)))) + ((Int.fdiv (44000) (5500)) * (Int.fmod ((Int.fdiv ((Int.ofNat i_1)) (5))) (25))))) (44000)))) + (2 * (Int.fmod (((((5000 * (Int.fdiv (44000) (5500))) + ((125 * (Int.fdiv (44000) (5500))) * (Int.fdiv ((Int.fdiv ((Int.ofNat i_1)) (5))) (25)))) + ((25 * (Int.fdiv (44000) (5500))) * (Int.fmod ((Int.ofNat i_1)) (5)))) + ((Int.fdiv (44000) (5500)) * (Int.fmod ((Int.fdiv ((Int.ofNat i_1)) (5))) (25))))) (44000))))), .bytes [100, 111, 109, 97, 105, 110], .u64Le ((Int.fdiv ((Int.ofNat i_0)) (2))), .u64Le ((Int.fmod ((Int.ofNat i_0)) (2))), .bytes [99, 111, 109, 112, 111, 110, 101, 110, 116], .u64Le (0)]) (w_3_0) w_4_0 ∧
  0 ≤ 0 ∧
  0 < 1 ∧
  1 ≤ 1 ∧
  (25) ≠ 0 ∧
  (25) ≠ 0 ∧
  0 ≤ (Int.fmod ((Int.ofNat i_3)) (25))

def scope_820 (backend : MxxRuntime.BackendContext) (hashModel : MxxRuntime.HashModel) (params : Params) (i_0 : Nat) (i_1 : Nat) (i_2 : Nat) (i_3 : Nat) (inputs : mxxMat1 × ByteArray × mxxMat1 × mxxMat1 × mxxMat1 × mxxMat1 × mxxMat1 × Unit) (outputs : mxxMat2 × mxxMat2 × Unit) : Prop :=
  let _params := params
  let _backend := backend
  let w_1_0 : mxxMat1 := inputs.1
  let w_3_0 : ByteArray := inputs.2.1
  let w_12_0 : mxxMat1 := inputs.2.2.1
  let w_13_0 : mxxMat1 := inputs.2.2.2.1
  let w_15_0 : mxxMat1 := inputs.2.2.2.2.1
  let w_23_0 : mxxMat1 := inputs.2.2.2.2.2.1
  let w_25_0 : mxxMat1 := inputs.2.2.2.2.2.2.1
  let w_0_0 : mxxMat2 := (MxxRuntime.unitRow ((Int.ofNat i_3)) : mxxMat2)
  let w_2_0 : Int := (Int.fdiv ((Int.ofNat i_3)) (25))
  ∃ (w_4_0 : mxxMat1),
    ∃ (w_5_0 : mxxMat3),
      ∃ (w_6_0 : mxxMat1),
        ∃ (w_7_0 : mxxMat3),
          ∃ (w_8_0 : mxxMat3),
            ∃ (w_9_0 : mxxMat4),
              ∃ (w_10_0 : mxxMat4),
                let w_11_0 : mxxMat3 := MxxRuntime.matrixMul w_1_0 w_10_0
                ∃ (w_14_0 : mxxMat3),
                  ∃ (w_16_0 : mxxMat3),
                    ∃ (w_17_0 : mxxMat3),
                      ∃ (w_18_0 : mxxMat4),
                        ∃ (w_19_0 : mxxMat4),
                          let w_20_0 : mxxMat3 := MxxRuntime.matrixMul w_12_0 w_19_0
                          let w_21_0 : mxxMat3 := MxxRuntime.matrixAdd w_11_0 w_20_0
                          ∃ (w_22_0 : mxxMat2),
                            let w_24_0 : mxxMat3 := MxxRuntime.matrixMul w_23_0 w_10_0
                            let w_26_0 : mxxMat3 := MxxRuntime.matrixMul w_25_0 w_19_0
                            let w_27_0 : mxxMat3 := MxxRuntime.matrixAdd w_24_0 w_26_0
                            ∃ (w_28_0 : mxxMat2),
                              scope_820.constraints_0 hashModel i_0 i_1 i_2 i_3 w_3_0 w_4_0 ∧
    scope_820.constraints_1 hashModel i_0 i_1 i_2 i_3 w_3_0 w_4_0 w_5_0 w_6_0 ∧
    scope_820.constraints_2 backend i_3 w_13_0 w_15_0 w_2_0 w_5_0 w_6_0 w_7_0 w_8_0 w_9_0 w_10_0 w_14_0 w_16_0 w_17_0 w_18_0 ∧
    scope_820.constraints_3 w_0_0 w_18_0 w_19_0 w_21_0 w_22_0 w_27_0 w_28_0 outputs

abbrev scope_1545.constraints_0 (w_1_0 : Fin 50 → mxxMat2) (w_8_0 : Fin 50 → mxxMat2) (w_4_0 : Int) (w_5_0 : mxxMat2) (w_6_0 : mxxMat2) (w_9_0 : mxxMat2) (w_10_0 : mxxMat2) (outputs : mxxMat2 × mxxMat2 × Unit) : Prop :=
  0 ≤ w_4_0 ∧
  w_4_0 < 50 ∧
  MxxRuntime.familyGetDynamic w_1_0 w_4_0 w_5_0 ∧
  0 ≤ w_4_0 ∧
  w_4_0 < 50 ∧
  MxxRuntime.familyGetDynamic w_8_0 w_4_0 w_9_0 ∧
  outputs = (w_6_0, (w_10_0, ()))

def scope_1545 (backend : MxxRuntime.BackendContext) (_ : MxxRuntime.HashModel) (params : Params) (_ : Nat) (_ : Nat) (_ : Nat) (i_3 : Nat) (inputs : mxxMat2 × mxxMat2 × (Fin 50 → mxxMat2) × (Fin 50 → mxxMat2) × Unit) (outputs : mxxMat2 × mxxMat2 × Unit) : Prop :=
  let _params := params
  let _backend := backend
  let w_0_0 : mxxMat2 := inputs.1
  let w_7_0 : mxxMat2 := inputs.2.1
  let w_1_0 : Fin 50 → mxxMat2 := inputs.2.2.1
  let w_8_0 : Fin 50 → mxxMat2 := inputs.2.2.2.1
  let w_2_0 : Int := (Int.ofNat i_3)
  let w_3_0 : Int := 2
  let w_4_0 : Int := (w_2_0 + w_3_0)
  ∃ (w_5_0 : mxxMat2),
    let w_6_0 : mxxMat2 := MxxRuntime.matrixAdd w_0_0 w_5_0
    ∃ (w_9_0 : mxxMat2),
      let w_10_0 : mxxMat2 := MxxRuntime.matrixAdd w_7_0 w_9_0
      scope_1545.constraints_0 w_1_0 w_8_0 w_4_0 w_5_0 w_6_0 w_9_0 w_10_0 outputs

abbrev scope_1314.InputType : Type :=
  mxxMat1 × mxxMat1 × mxxMat1 × mxxMat1 × ByteArray × (Fin 176000 → Int) × Int × mxxMat1 × mxxMat1 × mxxMat1 × mxxMat1 × ByteArray × (Fin 88000 → mxxMat1) × (Fin 88000 → mxxMat1) × Unit

set_option genInjectivity false in
set_option genSizeOf false in
structure scope_1314.Witness where
  w_6_0 : Int
  w_11_0 : Fin 50 → mxxMat2
  w_11_1 : Fin 50 → mxxMat2
  w_12_0 : mxxMat2
  w_13_0 : mxxMat2
  w_15_0 : mxxMat2
  w_16_0 : mxxMat2
  w_18_0 : mxxMat2
  w_18_1 : mxxMat2
  w_19_0 : mxxMat1
  w_21_0 : mxxMat1
  w_24_0 : mxxMat1
  w_26_0 : mxxMat1
  w_27_0 : mxxMat1
  w_28_0 : mxxMat1
  w_29_0 : Fin 50 → mxxMat2
  w_29_1 : Fin 50 → mxxMat2
  w_30_0 : mxxMat2
  w_31_0 : mxxMat2
  w_33_0 : mxxMat2
  w_34_0 : mxxMat2
  w_36_0 : mxxMat2
  w_36_1 : mxxMat2
  w_37_0 : mxxMat1
  w_40_0 : mxxMat1
  w_43_0 : mxxMat1
  w_46_0 : mxxMat1

abbrev scope_1314.constraints_3 (w_36_0 : mxxMat2) (w_36_1 : mxxMat2) (w_37_0 : mxxMat1) (w_38_0 : mxxMat1) (w_40_0 : mxxMat1) (w_41_0 : mxxMat1) (w_43_0 : mxxMat1) (w_44_0 : mxxMat1) (w_46_0 : mxxMat1) (w_47_0 : mxxMat1) (outputs : mxxMat1 × mxxMat1 × mxxMat1 × mxxMat1 × Unit) : Prop :=
  0 ≤ 0 ∧
  0 < 25 ∧
  25 ≤ 50 ∧
  MxxRuntime.sliceMatrix w_36_0 0 1 0 25 w_37_0 ∧
  0 ≤ 0 ∧
  0 < 1 ∧
  1 ≤ 1 ∧
  0 ≤ 25 ∧
  25 < 50 ∧
  50 ≤ 50 ∧
  MxxRuntime.sliceMatrix w_36_0 0 1 25 50 w_40_0 ∧
  0 ≤ 0 ∧
  0 < 1 ∧
  1 ≤ 1 ∧
  0 ≤ 0 ∧
  0 < 25 ∧
  25 ≤ 50 ∧
  MxxRuntime.sliceMatrix w_36_1 0 1 0 25 w_43_0 ∧
  0 ≤ 0 ∧
  0 < 1 ∧
  1 ≤ 1 ∧
  0 ≤ 25 ∧
  25 < 50 ∧
  50 ≤ 50 ∧
  MxxRuntime.sliceMatrix w_36_1 0 1 25 50 w_46_0 ∧
  outputs = (w_38_0, (w_41_0, (w_44_0, (w_47_0, ()))))

abbrev scope_1314.constraints_2 (backend : MxxRuntime.BackendContext) (hashModel : MxxRuntime.HashModel) (params : Params) (i_0 : Nat) (i_1 : Nat) (i_2 : Nat) (w_20_0 : ByteArray) (w_22_0 : Fin 88000 → mxxMat1) (w_25_0 : Fin 88000 → mxxMat1) (w_18_1 : mxxMat2) (w_19_0 : mxxMat1) (w_21_0 : mxxMat1) (w_23_0 : Int) (w_24_0 : mxxMat1) (w_26_0 : mxxMat1) (w_27_0 : mxxMat1) (w_28_0 : mxxMat1) (w_29_0 : Fin 50 → mxxMat2) (w_29_1 : Fin 50 → mxxMat2) (w_30_0 : mxxMat2) (w_31_0 : mxxMat2) (w_32_0 : mxxMat2) (w_33_0 : mxxMat2) (w_34_0 : mxxMat2) (w_35_0 : mxxMat2) (w_36_0 : mxxMat2) (w_36_1 : mxxMat2) : Prop :=
  (44000) ≠ 0 ∧
  0 ≤ w_23_0 ∧
  w_23_0 < 88000 ∧
  MxxRuntime.familyGetDynamic w_22_0 w_23_0 w_24_0 ∧
  0 ≤ w_23_0 ∧
  w_23_0 < 88000 ∧
  MxxRuntime.familyGetDynamic w_25_0 w_23_0 w_26_0 ∧
  0 ≤ 0 ∧
  0 < 1 ∧
  1 ≤ 1 ∧
  0 ≤ 0 ∧
  0 < 25 ∧
  25 ≤ 50 ∧
  MxxRuntime.sliceMatrix w_18_1 0 1 0 25 w_27_0 ∧
  0 ≤ 0 ∧
  0 < 1 ∧
  1 ≤ 1 ∧
  0 ≤ 25 ∧
  25 < 50 ∧
  50 ≤ 50 ∧
  MxxRuntime.sliceMatrix w_18_1 0 1 25 50 w_28_0 ∧
  (50) = 50 ∧
  (∀ i : Fin 50, scope_820 backend hashModel params i_0 i_1 i_2 i (w_19_0, (w_20_0, (w_21_0, (w_24_0, (w_26_0, (w_27_0, (w_28_0, ()))))))) ((w_29_0 i), ((w_29_1 i), ()))) ∧
  MxxRuntime.familyGetStatic w_29_0 (0) w_30_0 ∧
  MxxRuntime.familyGetStatic w_29_0 (1) w_31_0 ∧
  MxxRuntime.familyGetStatic w_29_1 (0) w_33_0 ∧
  MxxRuntime.familyGetStatic w_29_1 (1) w_34_0 ∧
  0 ≤ (48) ∧
  MxxIR.IterRuns (fun (i : Nat) (current next : mxxMat2 × mxxMat2 × Unit) => scope_1545 backend hashModel params i_0 i_1 i_2 i (current.1, (current.2.1, (w_29_0, (w_29_1, ())))) next) (Int.toNat (48)) (w_32_0, (w_35_0, ())) (w_36_0, (w_36_1, ())) ∧
  0 ≤ 0 ∧
  0 < 1 ∧
  1 ≤ 1

abbrev scope_1314.constraints_1 (w_18_0 : mxxMat2) (w_19_0 : mxxMat1) (w_21_0 : mxxMat1) : Prop :=
  0 < 1 ∧
  1 ≤ 1 ∧
  0 ≤ 0 ∧
  0 < 25 ∧
  25 ≤ 50 ∧
  MxxRuntime.sliceMatrix w_18_0 0 1 0 25 w_19_0 ∧
  0 ≤ 0 ∧
  0 < 1 ∧
  1 ≤ 1 ∧
  0 ≤ 25 ∧
  25 < 50 ∧
  50 ≤ 50 ∧
  MxxRuntime.sliceMatrix w_18_0 0 1 25 50 w_21_0 ∧
  (5500) ≠ 0 ∧
  (5500) ≠ 0 ∧
  (5) ≠ 0 ∧
  (25) ≠ 0 ∧
  (5500) ≠ 0 ∧
  (5) ≠ 0 ∧
  (5500) ≠ 0 ∧
  (5) ≠ 0 ∧
  (25) ≠ 0 ∧
  (44000) ≠ 0 ∧
  (5500) ≠ 0 ∧
  (5500) ≠ 0 ∧
  (5) ≠ 0 ∧
  (25) ≠ 0 ∧
  (5500) ≠ 0 ∧
  (5) ≠ 0 ∧
  (5500) ≠ 0 ∧
  (5) ≠ 0 ∧
  (25) ≠ 0

abbrev scope_1314.constraints_0 (backend : MxxRuntime.BackendContext) (hashModel : MxxRuntime.HashModel) (params : Params) (i_0 : Nat) (i_1 : Nat) (i_2 : Nat) (w_1_0 : ByteArray) (w_2_0 : Fin 176000 → Int) (w_7_0 : mxxMat1) (w_8_0 : mxxMat1) (w_9_0 : mxxMat1) (w_10_0 : mxxMat1) (w_5_0 : Int) (w_6_0 : Int) (w_11_0 : Fin 50 → mxxMat2) (w_11_1 : Fin 50 → mxxMat2) (w_12_0 : mxxMat2) (w_13_0 : mxxMat2) (w_14_0 : mxxMat2) (w_15_0 : mxxMat2) (w_16_0 : mxxMat2) (w_17_0 : mxxMat2) (w_18_0 : mxxMat2) (w_18_1 : mxxMat2) : Prop :=
  (5500) ≠ 0 ∧
  (5500) ≠ 0 ∧
  (5) ≠ 0 ∧
  (25) ≠ 0 ∧
  (5500) ≠ 0 ∧
  (5) ≠ 0 ∧
  (5500) ≠ 0 ∧
  (5) ≠ 0 ∧
  (25) ≠ 0 ∧
  (44000) ≠ 0 ∧
  (5500) ≠ 0 ∧
  (5500) ≠ 0 ∧
  (5) ≠ 0 ∧
  (25) ≠ 0 ∧
  (5500) ≠ 0 ∧
  (5) ≠ 0 ∧
  (5500) ≠ 0 ∧
  (5) ≠ 0 ∧
  (25) ≠ 0 ∧
  (44000) ≠ 0 ∧
  0 ≤ w_5_0 ∧
  w_5_0 < 176000 ∧
  MxxRuntime.familyGetDynamic w_2_0 w_5_0 w_6_0 ∧
  (50) = 50 ∧
  (∀ i : Fin 50, scope_819 backend hashModel params i_0 i_1 i_2 i (w_1_0, (w_6_0, (w_7_0, (w_8_0, (w_9_0, (w_10_0, ())))))) ((w_11_0 i), ((w_11_1 i), ()))) ∧
  MxxRuntime.familyGetStatic w_11_0 (0) w_12_0 ∧
  MxxRuntime.familyGetStatic w_11_0 (1) w_13_0 ∧
  MxxRuntime.familyGetStatic w_11_1 (0) w_15_0 ∧
  MxxRuntime.familyGetStatic w_11_1 (1) w_16_0 ∧
  0 ≤ (48) ∧
  MxxIR.IterRuns (fun (i : Nat) (current next : mxxMat2 × mxxMat2 × Unit) => scope_1544 backend hashModel params i_0 i_1 i_2 i (current.1, (current.2.1, (w_11_0, (w_11_1, ())))) next) (Int.toNat (48)) (w_14_0, (w_17_0, ())) (w_18_0, (w_18_1, ())) ∧
  0 ≤ 0

abbrev scope_1314.body (backend : MxxRuntime.BackendContext) (hashModel : MxxRuntime.HashModel) (params : Params) (i_0 : Nat) (i_1 : Nat) (i_2 : Nat) (inputs : (scope_1314.InputType)) (outputs : mxxMat1 × mxxMat1 × mxxMat1 × mxxMat1 × Unit) (witness : scope_1314.Witness) : Prop :=
  let _params := params
  let _backend := backend
  let w_0_0 : mxxMat1 := inputs.1
  let w_39_0 : mxxMat1 := inputs.2.1
  let w_42_0 : mxxMat1 := inputs.2.2.1
  let w_45_0 : mxxMat1 := inputs.2.2.2.1
  let w_1_0 : ByteArray := inputs.2.2.2.2.1
  let w_2_0 : Fin 176000 → Int := inputs.2.2.2.2.2.1
  let w_3_0 : Int := inputs.2.2.2.2.2.2.1
  let w_7_0 : mxxMat1 := inputs.2.2.2.2.2.2.2.1
  let w_8_0 : mxxMat1 := inputs.2.2.2.2.2.2.2.2.1
  let w_9_0 : mxxMat1 := inputs.2.2.2.2.2.2.2.2.2.1
  let w_10_0 : mxxMat1 := inputs.2.2.2.2.2.2.2.2.2.2.1
  let w_20_0 : ByteArray := inputs.2.2.2.2.2.2.2.2.2.2.2.1
  let w_22_0 : Fin 88000 → mxxMat1 := inputs.2.2.2.2.2.2.2.2.2.2.2.2.1
  let w_25_0 : Fin 88000 → mxxMat1 := inputs.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  let w_4_0 : Int := (((1 + (Int.ofNat i_2)) + (2 * (Int.fdiv (((((5000 * (Int.fdiv (44000) (5500))) + ((125 * (Int.fdiv (44000) (5500))) * (Int.fdiv ((Int.fdiv ((Int.ofNat i_1)) (5))) (25)))) + ((25 * (Int.fdiv (44000) (5500))) * (Int.fmod ((Int.ofNat i_1)) (5)))) + ((Int.fdiv (44000) (5500)) * (Int.fmod ((Int.fdiv ((Int.ofNat i_1)) (5))) (25))))) (44000)))) + (2 * (Int.fmod (((((5000 * (Int.fdiv (44000) (5500))) + ((125 * (Int.fdiv (44000) (5500))) * (Int.fdiv ((Int.fdiv ((Int.ofNat i_1)) (5))) (25)))) + ((25 * (Int.fdiv (44000) (5500))) * (Int.fmod ((Int.ofNat i_1)) (5)))) + ((Int.fdiv (44000) (5500)) * (Int.fmod ((Int.fdiv ((Int.ofNat i_1)) (5))) (25))))) (44000))))
  let w_5_0 : Int := (w_3_0 + w_4_0)
  let w_6_0 := witness.w_6_0
  let w_11_0 := witness.w_11_0
  let w_11_1 := witness.w_11_1
  let w_12_0 := witness.w_12_0
  let w_13_0 := witness.w_13_0
  let w_14_0 : mxxMat2 := MxxRuntime.matrixAdd w_12_0 w_13_0
  let w_15_0 := witness.w_15_0
  let w_16_0 := witness.w_16_0
  let w_17_0 : mxxMat2 := MxxRuntime.matrixAdd w_15_0 w_16_0
  let w_18_0 := witness.w_18_0
  let w_18_1 := witness.w_18_1
  let w_19_0 := witness.w_19_0
  let w_21_0 := witness.w_21_0
  let w_23_0 : Int := (((1 + (Int.ofNat i_2)) + (2 * (Int.fdiv (((((5000 * (Int.fdiv (44000) (5500))) + ((125 * (Int.fdiv (44000) (5500))) * (Int.fdiv ((Int.fdiv ((Int.ofNat i_1)) (5))) (25)))) + ((25 * (Int.fdiv (44000) (5500))) * (Int.fmod ((Int.ofNat i_1)) (5)))) + ((Int.fdiv (44000) (5500)) * (Int.fmod ((Int.fdiv ((Int.ofNat i_1)) (5))) (25))))) (44000)))) + (2 * (Int.fmod (((((5000 * (Int.fdiv (44000) (5500))) + ((125 * (Int.fdiv (44000) (5500))) * (Int.fdiv ((Int.fdiv ((Int.ofNat i_1)) (5))) (25)))) + ((25 * (Int.fdiv (44000) (5500))) * (Int.fmod ((Int.ofNat i_1)) (5)))) + ((Int.fdiv (44000) (5500)) * (Int.fmod ((Int.fdiv ((Int.ofNat i_1)) (5))) (25))))) (44000))))
  let w_24_0 := witness.w_24_0
  let w_26_0 := witness.w_26_0
  let w_27_0 := witness.w_27_0
  let w_28_0 := witness.w_28_0
  let w_29_0 := witness.w_29_0
  let w_29_1 := witness.w_29_1
  let w_30_0 := witness.w_30_0
  let w_31_0 := witness.w_31_0
  let w_32_0 : mxxMat2 := MxxRuntime.matrixAdd w_30_0 w_31_0
  let w_33_0 := witness.w_33_0
  let w_34_0 := witness.w_34_0
  let w_35_0 : mxxMat2 := MxxRuntime.matrixAdd w_33_0 w_34_0
  let w_36_0 := witness.w_36_0
  let w_36_1 := witness.w_36_1
  let w_37_0 := witness.w_37_0
  let w_38_0 : mxxMat1 := MxxRuntime.matrixAdd w_0_0 w_37_0
  let w_40_0 := witness.w_40_0
  let w_41_0 : mxxMat1 := MxxRuntime.matrixAdd w_39_0 w_40_0
  let w_43_0 := witness.w_43_0
  let w_44_0 : mxxMat1 := MxxRuntime.matrixAdd w_42_0 w_43_0
  let w_46_0 := witness.w_46_0
  let w_47_0 : mxxMat1 := MxxRuntime.matrixAdd w_45_0 w_46_0
  scope_1314.constraints_0 backend hashModel params i_0 i_1 i_2 w_1_0 w_2_0 w_7_0 w_8_0 w_9_0 w_10_0 w_5_0 w_6_0 w_11_0 w_11_1 w_12_0 w_13_0 w_14_0 w_15_0 w_16_0 w_17_0 w_18_0 w_18_1 ∧
    scope_1314.constraints_1 w_18_0 w_19_0 w_21_0 ∧
    scope_1314.constraints_2 backend hashModel params i_0 i_1 i_2 w_20_0 w_22_0 w_25_0 w_18_1 w_19_0 w_21_0 w_23_0 w_24_0 w_26_0 w_27_0 w_28_0 w_29_0 w_29_1 w_30_0 w_31_0 w_32_0 w_33_0 w_34_0 w_35_0 w_36_0 w_36_1 ∧
    scope_1314.constraints_3 w_36_0 w_36_1 w_37_0 w_38_0 w_40_0 w_41_0 w_43_0 w_44_0 w_46_0 w_47_0 outputs

def scope_1314 (backend : MxxRuntime.BackendContext) (hashModel : MxxRuntime.HashModel) (params : Params) (i_0 : Nat) (i_1 : Nat) (i_2 : Nat) (inputs : (scope_1314.InputType)) (outputs : mxxMat1 × mxxMat1 × mxxMat1 × mxxMat1 × Unit) : Prop :=
  ∃ witness : scope_1314.Witness,
    scope_1314.body backend hashModel params i_0 i_1 i_2 inputs outputs witness

abbrev scope_821.constraints_1 (backend : MxxRuntime.BackendContext) (i_3 : Nat) (w_12_0 : mxxMat1) (w_14_0 : mxxMat1) (w_0_0 : mxxMat2) (w_2_0 : Int) (w_13_0 : mxxMat3) (w_15_0 : mxxMat3) (w_16_0 : mxxMat3) (w_17_0 : mxxMat4) (w_18_0 : mxxMat4) (w_20_0 : mxxMat3) (w_21_0 : mxxMat2) (w_26_0 : mxxMat3) (w_27_0 : mxxMat2) (outputs : mxxMat2 × mxxMat2 × Unit) : Prop :=
  0 ≤ (Int.fmod ((Int.ofNat i_3)) (25)) ∧
  (Int.fmod ((Int.ofNat i_3)) (25)) < (1 + (Int.fmod ((Int.ofNat i_3)) (25))) ∧
  (1 + (Int.fmod ((Int.ofNat i_3)) (25))) ≤ 25 ∧
  MxxRuntime.sliceMatrix w_12_0 0 1 (Int.fmod ((Int.ofNat i_3)) (25)) (1 + (Int.fmod ((Int.ofNat i_3)) (25))) w_13_0 ∧
  0 ≤ 0 ∧
  0 < 1 ∧
  1 ≤ 1 ∧
  (25) ≠ 0 ∧
  (25) ≠ 0 ∧
  0 ≤ (Int.fmod ((Int.ofNat i_3)) (25)) ∧
  (Int.fmod ((Int.ofNat i_3)) (25)) < (1 + (Int.fmod ((Int.ofNat i_3)) (25))) ∧
  (1 + (Int.fmod ((Int.ofNat i_3)) (25))) ≤ 25 ∧
  MxxRuntime.sliceMatrix w_14_0 0 1 (Int.fmod ((Int.ofNat i_3)) (25)) (1 + (Int.fmod ((Int.ofNat i_3)) (25))) w_15_0 ∧
  0 ≤ w_2_0 ∧
  w_2_0 < 2 ∧
  2 = 2 ∧
  MxxRuntime.select w_2_0 [w_13_0, w_15_0] w_16_0 ∧
  MxxRuntime.gadgetDecomposeRuns backend 4096 25 w_16_0 w_17_0 ∧
  MxxRuntime.compactCenteredRebaseRuns 2048 w_17_0 w_18_0 ∧
  MxxRuntime.tensorRuns w_0_0 w_20_0 w_21_0 ∧
  MxxRuntime.tensorRuns w_0_0 w_26_0 w_27_0 ∧
  outputs = (w_21_0, (w_27_0, ()))

abbrev scope_821.constraints_0 (backend : MxxRuntime.BackendContext) (i_3 : Nat) (w_3_0 : mxxMat1) (w_5_0 : mxxMat1) (w_2_0 : Int) (w_4_0 : mxxMat3) (w_6_0 : mxxMat3) (w_7_0 : mxxMat3) (w_8_0 : mxxMat4) (w_9_0 : mxxMat4) : Prop :=
  0 ≤ ((Int.ofNat i_3)) ∧
  ((Int.ofNat i_3)) < 50 ∧
  (25) ≠ 0 ∧
  0 ≤ 0 ∧
  0 < 1 ∧
  1 ≤ 1 ∧
  (25) ≠ 0 ∧
  (25) ≠ 0 ∧
  0 ≤ (Int.fmod ((Int.ofNat i_3)) (25)) ∧
  (Int.fmod ((Int.ofNat i_3)) (25)) < (1 + (Int.fmod ((Int.ofNat i_3)) (25))) ∧
  (1 + (Int.fmod ((Int.ofNat i_3)) (25))) ≤ 25 ∧
  MxxRuntime.sliceMatrix w_3_0 0 1 (Int.fmod ((Int.ofNat i_3)) (25)) (1 + (Int.fmod ((Int.ofNat i_3)) (25))) w_4_0 ∧
  0 ≤ 0 ∧
  0 < 1 ∧
  1 ≤ 1 ∧
  (25) ≠ 0 ∧
  (25) ≠ 0 ∧
  0 ≤ (Int.fmod ((Int.ofNat i_3)) (25)) ∧
  (Int.fmod ((Int.ofNat i_3)) (25)) < (1 + (Int.fmod ((Int.ofNat i_3)) (25))) ∧
  (1 + (Int.fmod ((Int.ofNat i_3)) (25))) ≤ 25 ∧
  MxxRuntime.sliceMatrix w_5_0 0 1 (Int.fmod ((Int.ofNat i_3)) (25)) (1 + (Int.fmod ((Int.ofNat i_3)) (25))) w_6_0 ∧
  0 ≤ w_2_0 ∧
  w_2_0 < 2 ∧
  2 = 2 ∧
  MxxRuntime.select w_2_0 [w_4_0, w_6_0] w_7_0 ∧
  MxxRuntime.gadgetDecomposeRuns backend 4096 25 w_7_0 w_8_0 ∧
  MxxRuntime.compactCenteredRebaseRuns 2048 w_8_0 w_9_0 ∧
  0 ≤ 0 ∧
  0 < 1 ∧
  1 ≤ 1 ∧
  (25) ≠ 0 ∧
  (25) ≠ 0

def scope_821 (backend : MxxRuntime.BackendContext) (_ : MxxRuntime.HashModel) (params : Params) (_ : Nat) (_ : Nat) (_ : Nat) (i_3 : Nat) (inputs : mxxMat1 × mxxMat1 × mxxMat1 × mxxMat1 × mxxMat1 × mxxMat1 × mxxMat1 × mxxMat1 × Unit) (outputs : mxxMat2 × mxxMat2 × Unit) : Prop :=
  let _params := params
  let _backend := backend
  let w_1_0 : mxxMat1 := inputs.1
  let w_3_0 : mxxMat1 := inputs.2.1
  let w_5_0 : mxxMat1 := inputs.2.2.1
  let w_11_0 : mxxMat1 := inputs.2.2.2.1
  let w_12_0 : mxxMat1 := inputs.2.2.2.2.1
  let w_14_0 : mxxMat1 := inputs.2.2.2.2.2.1
  let w_22_0 : mxxMat1 := inputs.2.2.2.2.2.2.1
  let w_24_0 : mxxMat1 := inputs.2.2.2.2.2.2.2.1
  let w_0_0 : mxxMat2 := (MxxRuntime.unitRow ((Int.ofNat i_3)) : mxxMat2)
  let w_2_0 : Int := (Int.fdiv ((Int.ofNat i_3)) (25))
  ∃ (w_4_0 : mxxMat3),
    ∃ (w_6_0 : mxxMat3),
      ∃ (w_7_0 : mxxMat3),
        ∃ (w_8_0 : mxxMat4),
          ∃ (w_9_0 : mxxMat4),
            let w_10_0 : mxxMat3 := MxxRuntime.matrixMul w_1_0 w_9_0
            ∃ (w_13_0 : mxxMat3),
              ∃ (w_15_0 : mxxMat3),
                ∃ (w_16_0 : mxxMat3),
                  ∃ (w_17_0 : mxxMat4),
                    ∃ (w_18_0 : mxxMat4),
                      let w_19_0 : mxxMat3 := MxxRuntime.matrixMul w_11_0 w_18_0
                      let w_20_0 : mxxMat3 := MxxRuntime.matrixAdd w_10_0 w_19_0
                      ∃ (w_21_0 : mxxMat2),
                        let w_23_0 : mxxMat3 := MxxRuntime.matrixMul w_22_0 w_9_0
                        let w_25_0 : mxxMat3 := MxxRuntime.matrixMul w_24_0 w_18_0
                        let w_26_0 : mxxMat3 := MxxRuntime.matrixAdd w_23_0 w_25_0
                        ∃ (w_27_0 : mxxMat2),
                          scope_821.constraints_0 backend i_3 w_3_0 w_5_0 w_2_0 w_4_0 w_6_0 w_7_0 w_8_0 w_9_0 ∧
    scope_821.constraints_1 backend i_3 w_12_0 w_14_0 w_0_0 w_2_0 w_13_0 w_15_0 w_16_0 w_17_0 w_18_0 w_20_0 w_21_0 w_26_0 w_27_0 outputs

abbrev scope_1546.constraints_0 (w_1_0 : Fin 50 → mxxMat2) (w_8_0 : Fin 50 → mxxMat2) (w_4_0 : Int) (w_5_0 : mxxMat2) (w_6_0 : mxxMat2) (w_9_0 : mxxMat2) (w_10_0 : mxxMat2) (outputs : mxxMat2 × mxxMat2 × Unit) : Prop :=
  0 ≤ w_4_0 ∧
  w_4_0 < 50 ∧
  MxxRuntime.familyGetDynamic w_1_0 w_4_0 w_5_0 ∧
  0 ≤ w_4_0 ∧
  w_4_0 < 50 ∧
  MxxRuntime.familyGetDynamic w_8_0 w_4_0 w_9_0 ∧
  outputs = (w_6_0, (w_10_0, ()))

def scope_1546 (backend : MxxRuntime.BackendContext) (_ : MxxRuntime.HashModel) (params : Params) (_ : Nat) (_ : Nat) (_ : Nat) (i_3 : Nat) (inputs : mxxMat2 × mxxMat2 × (Fin 50 → mxxMat2) × (Fin 50 → mxxMat2) × Unit) (outputs : mxxMat2 × mxxMat2 × Unit) : Prop :=
  let _params := params
  let _backend := backend
  let w_0_0 : mxxMat2 := inputs.1
  let w_7_0 : mxxMat2 := inputs.2.1
  let w_1_0 : Fin 50 → mxxMat2 := inputs.2.2.1
  let w_8_0 : Fin 50 → mxxMat2 := inputs.2.2.2.1
  let w_2_0 : Int := (Int.ofNat i_3)
  let w_3_0 : Int := 2
  let w_4_0 : Int := (w_2_0 + w_3_0)
  ∃ (w_5_0 : mxxMat2),
    let w_6_0 : mxxMat2 := MxxRuntime.matrixAdd w_0_0 w_5_0
    ∃ (w_9_0 : mxxMat2),
      let w_10_0 : mxxMat2 := MxxRuntime.matrixAdd w_7_0 w_9_0
      scope_1546.constraints_0 w_1_0 w_8_0 w_4_0 w_5_0 w_6_0 w_9_0 w_10_0 outputs

abbrev scope_822.constraints_1 (backend : MxxRuntime.BackendContext) (hashModel : MxxRuntime.HashModel) (i_0 : Nat) (i_3 : Nat) (w_1_0 : ByteArray) (w_2_0 : Int) (w_14_0 : mxxMat1) (w_16_0 : mxxMat1) (w_0_0 : mxxMat2) (w_4_0 : Int) (w_15_0 : mxxMat3) (w_17_0 : mxxMat3) (w_18_0 : mxxMat3) (w_19_0 : mxxMat4) (w_20_0 : mxxMat4) (w_22_0 : mxxMat3) (w_23_0 : mxxMat2) (w_24_0 : mxxMat1) (w_26_0 : mxxMat1) (w_28_0 : mxxMat3) (w_29_0 : mxxMat2) (outputs : mxxMat2 × mxxMat2 × Unit) : Prop :=
  0 < 1 ∧
  1 ≤ 1 ∧
  (25) ≠ 0 ∧
  (25) ≠ 0 ∧
  0 ≤ (Int.fmod ((Int.ofNat i_3)) (25)) ∧
  (Int.fmod ((Int.ofNat i_3)) (25)) < (1 + (Int.fmod ((Int.ofNat i_3)) (25))) ∧
  (1 + (Int.fmod ((Int.ofNat i_3)) (25))) ≤ 25 ∧
  MxxRuntime.sliceMatrix w_14_0 0 1 (Int.fmod ((Int.ofNat i_3)) (25)) (1 + (Int.fmod ((Int.ofNat i_3)) (25))) w_15_0 ∧
  0 ≤ 0 ∧
  0 < 1 ∧
  1 ≤ 1 ∧
  (25) ≠ 0 ∧
  (25) ≠ 0 ∧
  0 ≤ (Int.fmod ((Int.ofNat i_3)) (25)) ∧
  (Int.fmod ((Int.ofNat i_3)) (25)) < (1 + (Int.fmod ((Int.ofNat i_3)) (25))) ∧
  (1 + (Int.fmod ((Int.ofNat i_3)) (25))) ≤ 25 ∧
  MxxRuntime.sliceMatrix w_16_0 0 1 (Int.fmod ((Int.ofNat i_3)) (25)) (1 + (Int.fmod ((Int.ofNat i_3)) (25))) w_17_0 ∧
  0 ≤ w_4_0 ∧
  w_4_0 < 2 ∧
  2 = 2 ∧
  MxxRuntime.select w_4_0 [w_15_0, w_17_0] w_18_0 ∧
  MxxRuntime.gadgetDecomposeRuns backend 4096 25 w_18_0 w_19_0 ∧
  MxxRuntime.compactCenteredRebaseRuns 2048 w_19_0 w_20_0 ∧
  MxxRuntime.tensorRuns w_0_0 w_22_0 w_23_0 ∧
  (2) ≠ 0 ∧
  MxxRuntime.hashSample (hashModel) ([114, 110, 115, 45, 98, 103, 103, 47, 114, 111, 111, 116, 45, 108, 117, 116, 45, 97]) ([.integer w_2_0, .bytes [100, 111, 109, 97, 105, 110], .u64Le ((Int.fdiv ((Int.ofNat i_0)) (2))), .bytes [99, 111, 109, 112, 111, 110, 101, 110, 116], .u64Le (2)]) (w_1_0) w_24_0 ∧
  (2) ≠ 0 ∧
  MxxRuntime.hashSample (hashModel) ([114, 110, 115, 45, 98, 103, 103, 47, 114, 111, 111, 116, 45, 108, 117, 116, 45, 97]) ([.integer w_2_0, .bytes [100, 111, 109, 97, 105, 110], .u64Le ((Int.fdiv ((Int.ofNat i_0)) (2))), .bytes [99, 111, 109, 112, 111, 110, 101, 110, 116], .u64Le (3)]) (w_1_0) w_26_0 ∧
  MxxRuntime.tensorRuns w_0_0 w_28_0 w_29_0 ∧
  outputs = (w_23_0, (w_29_0, ()))

abbrev scope_822.constraints_0 (backend : MxxRuntime.BackendContext) (hashModel : MxxRuntime.HashModel) (i_0 : Nat) (i_3 : Nat) (w_1_0 : ByteArray) (w_2_0 : Int) (w_5_0 : mxxMat1) (w_7_0 : mxxMat1) (w_3_0 : mxxMat1) (w_4_0 : Int) (w_6_0 : mxxMat3) (w_8_0 : mxxMat3) (w_9_0 : mxxMat3) (w_10_0 : mxxMat4) (w_11_0 : mxxMat4) (w_13_0 : mxxMat1) : Prop :=
  0 ≤ ((Int.ofNat i_3)) ∧
  ((Int.ofNat i_3)) < 50 ∧
  (2) ≠ 0 ∧
  MxxRuntime.hashSample (hashModel) ([114, 110, 115, 45, 98, 103, 103, 47, 114, 111, 111, 116, 45, 108, 117, 116, 45, 97]) ([.integer w_2_0, .bytes [100, 111, 109, 97, 105, 110], .u64Le ((Int.fdiv ((Int.ofNat i_0)) (2))), .bytes [99, 111, 109, 112, 111, 110, 101, 110, 116], .u64Le (0)]) (w_1_0) w_3_0 ∧
  (25) ≠ 0 ∧
  0 ≤ 0 ∧
  0 < 1 ∧
  1 ≤ 1 ∧
  (25) ≠ 0 ∧
  (25) ≠ 0 ∧
  0 ≤ (Int.fmod ((Int.ofNat i_3)) (25)) ∧
  (Int.fmod ((Int.ofNat i_3)) (25)) < (1 + (Int.fmod ((Int.ofNat i_3)) (25))) ∧
  (1 + (Int.fmod ((Int.ofNat i_3)) (25))) ≤ 25 ∧
  MxxRuntime.sliceMatrix w_5_0 0 1 (Int.fmod ((Int.ofNat i_3)) (25)) (1 + (Int.fmod ((Int.ofNat i_3)) (25))) w_6_0 ∧
  0 ≤ 0 ∧
  0 < 1 ∧
  1 ≤ 1 ∧
  (25) ≠ 0 ∧
  (25) ≠ 0 ∧
  0 ≤ (Int.fmod ((Int.ofNat i_3)) (25)) ∧
  (Int.fmod ((Int.ofNat i_3)) (25)) < (1 + (Int.fmod ((Int.ofNat i_3)) (25))) ∧
  (1 + (Int.fmod ((Int.ofNat i_3)) (25))) ≤ 25 ∧
  MxxRuntime.sliceMatrix w_7_0 0 1 (Int.fmod ((Int.ofNat i_3)) (25)) (1 + (Int.fmod ((Int.ofNat i_3)) (25))) w_8_0 ∧
  0 ≤ w_4_0 ∧
  w_4_0 < 2 ∧
  2 = 2 ∧
  MxxRuntime.select w_4_0 [w_6_0, w_8_0] w_9_0 ∧
  MxxRuntime.gadgetDecomposeRuns backend 4096 25 w_9_0 w_10_0 ∧
  MxxRuntime.compactCenteredRebaseRuns 2048 w_10_0 w_11_0 ∧
  (2) ≠ 0 ∧
  MxxRuntime.hashSample (hashModel) ([114, 110, 115, 45, 98, 103, 103, 47, 114, 111, 111, 116, 45, 108, 117, 116, 45, 97]) ([.integer w_2_0, .bytes [100, 111, 109, 97, 105, 110], .u64Le ((Int.fdiv ((Int.ofNat i_0)) (2))), .bytes [99, 111, 109, 112, 111, 110, 101, 110, 116], .u64Le (1)]) (w_1_0) w_13_0 ∧
  0 ≤ 0

def scope_822 (backend : MxxRuntime.BackendContext) (hashModel : MxxRuntime.HashModel) (params : Params) (i_0 : Nat) (_ : Nat) (_ : Nat) (i_3 : Nat) (inputs : ByteArray × Int × mxxMat1 × mxxMat1 × mxxMat1 × mxxMat1 × Unit) (outputs : mxxMat2 × mxxMat2 × Unit) : Prop :=
  let _params := params
  let _backend := backend
  let w_1_0 : ByteArray := inputs.1
  let w_2_0 : Int := inputs.2.1
  let w_5_0 : mxxMat1 := inputs.2.2.1
  let w_7_0 : mxxMat1 := inputs.2.2.2.1
  let w_14_0 : mxxMat1 := inputs.2.2.2.2.1
  let w_16_0 : mxxMat1 := inputs.2.2.2.2.2.1
  let w_0_0 : mxxMat2 := (MxxRuntime.unitRow ((Int.ofNat i_3)) : mxxMat2)
  ∃ (w_3_0 : mxxMat1),
    let w_4_0 : Int := (Int.fdiv ((Int.ofNat i_3)) (25))
    ∃ (w_6_0 : mxxMat3),
      ∃ (w_8_0 : mxxMat3),
        ∃ (w_9_0 : mxxMat3),
          ∃ (w_10_0 : mxxMat4),
            ∃ (w_11_0 : mxxMat4),
              let w_12_0 : mxxMat3 := MxxRuntime.matrixMul w_3_0 w_11_0
              ∃ (w_13_0 : mxxMat1),
                ∃ (w_15_0 : mxxMat3),
                  ∃ (w_17_0 : mxxMat3),
                    ∃ (w_18_0 : mxxMat3),
                      ∃ (w_19_0 : mxxMat4),
                        ∃ (w_20_0 : mxxMat4),
                          let w_21_0 : mxxMat3 := MxxRuntime.matrixMul w_13_0 w_20_0
                          let w_22_0 : mxxMat3 := MxxRuntime.matrixAdd w_12_0 w_21_0
                          ∃ (w_23_0 : mxxMat2),
                            ∃ (w_24_0 : mxxMat1),
                              let w_25_0 : mxxMat3 := MxxRuntime.matrixMul w_24_0 w_11_0
                              ∃ (w_26_0 : mxxMat1),
                                let w_27_0 : mxxMat3 := MxxRuntime.matrixMul w_26_0 w_20_0
                                let w_28_0 : mxxMat3 := MxxRuntime.matrixAdd w_25_0 w_27_0
                                ∃ (w_29_0 : mxxMat2),
                                  scope_822.constraints_0 backend hashModel i_0 i_3 w_1_0 w_2_0 w_5_0 w_7_0 w_3_0 w_4_0 w_6_0 w_8_0 w_9_0 w_10_0 w_11_0 w_13_0 ∧
    scope_822.constraints_1 backend hashModel i_0 i_3 w_1_0 w_2_0 w_14_0 w_16_0 w_0_0 w_4_0 w_15_0 w_17_0 w_18_0 w_19_0 w_20_0 w_22_0 w_23_0 w_24_0 w_26_0 w_28_0 w_29_0 outputs

abbrev scope_1547.constraints_0 (w_1_0 : Fin 50 → mxxMat2) (w_8_0 : Fin 50 → mxxMat2) (w_4_0 : Int) (w_5_0 : mxxMat2) (w_6_0 : mxxMat2) (w_9_0 : mxxMat2) (w_10_0 : mxxMat2) (outputs : mxxMat2 × mxxMat2 × Unit) : Prop :=
  0 ≤ w_4_0 ∧
  w_4_0 < 50 ∧
  MxxRuntime.familyGetDynamic w_1_0 w_4_0 w_5_0 ∧
  0 ≤ w_4_0 ∧
  w_4_0 < 50 ∧
  MxxRuntime.familyGetDynamic w_8_0 w_4_0 w_9_0 ∧
  outputs = (w_6_0, (w_10_0, ()))

def scope_1547 (backend : MxxRuntime.BackendContext) (_ : MxxRuntime.HashModel) (params : Params) (_ : Nat) (_ : Nat) (_ : Nat) (i_3 : Nat) (inputs : mxxMat2 × mxxMat2 × (Fin 50 → mxxMat2) × (Fin 50 → mxxMat2) × Unit) (outputs : mxxMat2 × mxxMat2 × Unit) : Prop :=
  let _params := params
  let _backend := backend
  let w_0_0 : mxxMat2 := inputs.1
  let w_7_0 : mxxMat2 := inputs.2.1
  let w_1_0 : Fin 50 → mxxMat2 := inputs.2.2.1
  let w_8_0 : Fin 50 → mxxMat2 := inputs.2.2.2.1
  let w_2_0 : Int := (Int.ofNat i_3)
  let w_3_0 : Int := 2
  let w_4_0 : Int := (w_2_0 + w_3_0)
  ∃ (w_5_0 : mxxMat2),
    let w_6_0 : mxxMat2 := MxxRuntime.matrixAdd w_0_0 w_5_0
    ∃ (w_9_0 : mxxMat2),
      let w_10_0 : mxxMat2 := MxxRuntime.matrixAdd w_7_0 w_9_0
      scope_1547.constraints_0 w_1_0 w_8_0 w_4_0 w_5_0 w_6_0 w_9_0 w_10_0 outputs

abbrev scope_1315.InputType : Type :=
  mxxMat1 × mxxMat1 × mxxMat1 × mxxMat1 × ByteArray × mxxMat1 × (Fin 8 → mxxMat1) × (Fin 8 → mxxMat1) × mxxMat1 × (Fin 8 → mxxMat1) × (Fin 8 → mxxMat1) × mxxMat1 × mxxMat1 × Unit

set_option genInjectivity false in
set_option genSizeOf false in
structure scope_1315.Witness where
  w_4_0 : mxxMat1
  w_7_0 : mxxMat1
  w_9_0 : mxxMat1
  w_11_0 : mxxMat1
  w_13_0 : mxxMat1
  w_15_0 : mxxMat1
  w_17_0 : mxxMat1
  w_19_0 : mxxMat1
  w_20_0 : Fin 50 → mxxMat2
  w_20_1 : Fin 50 → mxxMat2
  w_21_0 : mxxMat2
  w_22_0 : mxxMat2
  w_24_0 : mxxMat2
  w_25_0 : mxxMat2
  w_27_0 : mxxMat2
  w_27_1 : mxxMat2
  w_28_0 : mxxMat1
  w_29_0 : mxxMat1
  w_30_0 : mxxMat1
  w_31_0 : mxxMat1
  w_32_0 : Fin 50 → mxxMat2
  w_32_1 : Fin 50 → mxxMat2
  w_33_0 : mxxMat2
  w_34_0 : mxxMat2
  w_36_0 : mxxMat2
  w_37_0 : mxxMat2
  w_39_0 : mxxMat2
  w_39_1 : mxxMat2
  w_40_0 : mxxMat1
  w_43_0 : mxxMat1
  w_46_0 : mxxMat1
  w_49_0 : mxxMat1

abbrev scope_1315.constraints_3 (w_39_1 : mxxMat2) (w_41_0 : mxxMat1) (w_44_0 : mxxMat1) (w_47_0 : mxxMat1) (w_49_0 : mxxMat1) (w_50_0 : mxxMat1) (outputs : mxxMat1 × mxxMat1 × mxxMat1 × mxxMat1 × Unit) : Prop :=
  50 ≤ 50 ∧
  MxxRuntime.sliceMatrix w_39_1 0 1 25 50 w_49_0 ∧
  outputs = (w_41_0, (w_44_0, (w_47_0, (w_50_0, ()))))

abbrev scope_1315.constraints_2 (backend : MxxRuntime.BackendContext) (hashModel : MxxRuntime.HashModel) (params : Params) (i_0 : Nat) (i_1 : Nat) (i_2 : Nat) (w_32_0 : Fin 50 → mxxMat2) (w_32_1 : Fin 50 → mxxMat2) (w_33_0 : mxxMat2) (w_34_0 : mxxMat2) (w_35_0 : mxxMat2) (w_36_0 : mxxMat2) (w_37_0 : mxxMat2) (w_38_0 : mxxMat2) (w_39_0 : mxxMat2) (w_39_1 : mxxMat2) (w_40_0 : mxxMat1) (w_43_0 : mxxMat1) (w_46_0 : mxxMat1) : Prop :=
  MxxRuntime.familyGetStatic w_32_0 (0) w_33_0 ∧
  MxxRuntime.familyGetStatic w_32_0 (1) w_34_0 ∧
  MxxRuntime.familyGetStatic w_32_1 (0) w_36_0 ∧
  MxxRuntime.familyGetStatic w_32_1 (1) w_37_0 ∧
  0 ≤ (48) ∧
  MxxIR.IterRuns (fun (i : Nat) (current next : mxxMat2 × mxxMat2 × Unit) => scope_1547 backend hashModel params i_0 i_1 i_2 i (current.1, (current.2.1, (w_32_0, (w_32_1, ())))) next) (Int.toNat (48)) (w_35_0, (w_38_0, ())) (w_39_0, (w_39_1, ())) ∧
  0 ≤ 0 ∧
  0 < 1 ∧
  1 ≤ 1 ∧
  0 ≤ 0 ∧
  0 < 25 ∧
  25 ≤ 50 ∧
  MxxRuntime.sliceMatrix w_39_0 0 1 0 25 w_40_0 ∧
  0 ≤ 0 ∧
  0 < 1 ∧
  1 ≤ 1 ∧
  0 ≤ 25 ∧
  25 < 50 ∧
  50 ≤ 50 ∧
  MxxRuntime.sliceMatrix w_39_0 0 1 25 50 w_43_0 ∧
  0 ≤ 0 ∧
  0 < 1 ∧
  1 ≤ 1 ∧
  0 ≤ 0 ∧
  0 < 25 ∧
  25 ≤ 50 ∧
  MxxRuntime.sliceMatrix w_39_1 0 1 0 25 w_46_0 ∧
  0 ≤ 0 ∧
  0 < 1 ∧
  1 ≤ 1 ∧
  0 ≤ 25 ∧
  25 < 50

abbrev scope_1315.constraints_1 (backend : MxxRuntime.BackendContext) (hashModel : MxxRuntime.HashModel) (params : Params) (i_0 : Nat) (i_1 : Nat) (i_2 : Nat) (w_1_0 : ByteArray) (w_2_0 : Int) (w_20_0 : Fin 50 → mxxMat2) (w_20_1 : Fin 50 → mxxMat2) (w_23_0 : mxxMat2) (w_26_0 : mxxMat2) (w_27_0 : mxxMat2) (w_27_1 : mxxMat2) (w_28_0 : mxxMat1) (w_29_0 : mxxMat1) (w_30_0 : mxxMat1) (w_31_0 : mxxMat1) (w_32_0 : Fin 50 → mxxMat2) (w_32_1 : Fin 50 → mxxMat2) : Prop :=
  0 ≤ (48) ∧
  MxxIR.IterRuns (fun (i : Nat) (current next : mxxMat2 × mxxMat2 × Unit) => scope_1546 backend hashModel params i_0 i_1 i_2 i (current.1, (current.2.1, (w_20_0, (w_20_1, ())))) next) (Int.toNat (48)) (w_23_0, (w_26_0, ())) (w_27_0, (w_27_1, ())) ∧
  0 ≤ 0 ∧
  0 < 1 ∧
  1 ≤ 1 ∧
  0 ≤ 0 ∧
  0 < 25 ∧
  25 ≤ 50 ∧
  MxxRuntime.sliceMatrix w_27_0 0 1 0 25 w_28_0 ∧
  0 ≤ 0 ∧
  0 < 1 ∧
  1 ≤ 1 ∧
  0 ≤ 25 ∧
  25 < 50 ∧
  50 ≤ 50 ∧
  MxxRuntime.sliceMatrix w_27_0 0 1 25 50 w_29_0 ∧
  0 ≤ 0 ∧
  0 < 1 ∧
  1 ≤ 1 ∧
  0 ≤ 0 ∧
  0 < 25 ∧
  25 ≤ 50 ∧
  MxxRuntime.sliceMatrix w_27_1 0 1 0 25 w_30_0 ∧
  0 ≤ 0 ∧
  0 < 1 ∧
  1 ≤ 1 ∧
  0 ≤ 25 ∧
  25 < 50 ∧
  50 ≤ 50 ∧
  MxxRuntime.sliceMatrix w_27_1 0 1 25 50 w_31_0 ∧
  (50) = 50 ∧
  (∀ i : Fin 50, scope_822 backend hashModel params i_0 i_1 i_2 i (w_1_0, (w_2_0, (w_28_0, (w_29_0, (w_30_0, (w_31_0, ())))))) ((w_32_0 i), ((w_32_1 i), ())))

abbrev scope_1315.constraints_0 (backend : MxxRuntime.BackendContext) (hashModel : MxxRuntime.HashModel) (params : Params) (i_0 : Nat) (i_1 : Nat) (i_2 : Nat) (w_3_0 : mxxMat1) (w_5_0 : Fin 8 → mxxMat1) (w_8_0 : Fin 8 → mxxMat1) (w_10_0 : mxxMat1) (w_12_0 : Fin 8 → mxxMat1) (w_14_0 : Fin 8 → mxxMat1) (w_16_0 : mxxMat1) (w_18_0 : mxxMat1) (w_4_0 : mxxMat1) (w_6_0 : Int) (w_7_0 : mxxMat1) (w_9_0 : mxxMat1) (w_11_0 : mxxMat1) (w_13_0 : mxxMat1) (w_15_0 : mxxMat1) (w_17_0 : mxxMat1) (w_19_0 : mxxMat1) (w_20_0 : Fin 50 → mxxMat2) (w_20_1 : Fin 50 → mxxMat2) (w_21_0 : mxxMat2) (w_22_0 : mxxMat2) (w_24_0 : mxxMat2) (w_25_0 : mxxMat2) : Prop :=
  0 ≤ ((Int.ofNat i_2)) ∧
  ((Int.ofNat i_2)) < 8 ∧
  0 ≤ ((Int.ofNat i_2)) ∧
  ((Int.ofNat i_2)) < 8 ∧
  MxxRuntime.ringAutomorphismRuns ((MxxIR.selectInt ((Int.ofNat i_2)) [(1), (3), (5), (7), (9), (11), (13), (15)])) w_3_0 w_4_0 ∧
  0 ≤ w_6_0 ∧
  w_6_0 < 8 ∧
  MxxRuntime.familyGetDynamic w_5_0 w_6_0 w_7_0 ∧
  0 ≤ w_6_0 ∧
  w_6_0 < 8 ∧
  MxxRuntime.familyGetDynamic w_8_0 w_6_0 w_9_0 ∧
  0 ≤ ((Int.ofNat i_2)) ∧
  ((Int.ofNat i_2)) < 8 ∧
  MxxRuntime.ringAutomorphismRuns ((MxxIR.selectInt ((Int.ofNat i_2)) [(1), (3), (5), (7), (9), (11), (13), (15)])) w_10_0 w_11_0 ∧
  0 ≤ w_6_0 ∧
  w_6_0 < 8 ∧
  MxxRuntime.familyGetDynamic w_12_0 w_6_0 w_13_0 ∧
  0 ≤ w_6_0 ∧
  w_6_0 < 8 ∧
  MxxRuntime.familyGetDynamic w_14_0 w_6_0 w_15_0 ∧
  0 ≤ ((Int.ofNat i_2)) ∧
  ((Int.ofNat i_2)) < 8 ∧
  MxxRuntime.ringAutomorphismRuns ((MxxIR.selectInt ((Int.ofNat i_2)) [(1), (3), (5), (7), (9), (11), (13), (15)])) w_16_0 w_17_0 ∧
  0 ≤ ((Int.ofNat i_2)) ∧
  ((Int.ofNat i_2)) < 8 ∧
  MxxRuntime.ringAutomorphismRuns ((MxxIR.selectInt ((Int.ofNat i_2)) [(1), (3), (5), (7), (9), (11), (13), (15)])) w_18_0 w_19_0 ∧
  (50) = 50 ∧
  (∀ i : Fin 50, scope_821 backend hashModel params i_0 i_1 i_2 i (w_4_0, (w_7_0, (w_9_0, (w_11_0, (w_13_0, (w_15_0, (w_17_0, (w_19_0, ())))))))) ((w_20_0 i), ((w_20_1 i), ()))) ∧
  MxxRuntime.familyGetStatic w_20_0 (0) w_21_0 ∧
  MxxRuntime.familyGetStatic w_20_0 (1) w_22_0 ∧
  MxxRuntime.familyGetStatic w_20_1 (0) w_24_0 ∧
  MxxRuntime.familyGetStatic w_20_1 (1) w_25_0

abbrev scope_1315.body (backend : MxxRuntime.BackendContext) (hashModel : MxxRuntime.HashModel) (params : Params) (i_0 : Nat) (i_1 : Nat) (i_2 : Nat) (inputs : (scope_1315.InputType)) (outputs : mxxMat1 × mxxMat1 × mxxMat1 × mxxMat1 × Unit) (witness : scope_1315.Witness) : Prop :=
  let _params := params
  let _backend := backend
  let w_0_0 : mxxMat1 := inputs.1
  let w_42_0 : mxxMat1 := inputs.2.1
  let w_45_0 : mxxMat1 := inputs.2.2.1
  let w_48_0 : mxxMat1 := inputs.2.2.2.1
  let w_1_0 : ByteArray := inputs.2.2.2.2.1
  let w_3_0 : mxxMat1 := inputs.2.2.2.2.2.1
  let w_5_0 : Fin 8 → mxxMat1 := inputs.2.2.2.2.2.2.1
  let w_8_0 : Fin 8 → mxxMat1 := inputs.2.2.2.2.2.2.2.1
  let w_10_0 : mxxMat1 := inputs.2.2.2.2.2.2.2.2.1
  let w_12_0 : Fin 8 → mxxMat1 := inputs.2.2.2.2.2.2.2.2.2.1
  let w_14_0 : Fin 8 → mxxMat1 := inputs.2.2.2.2.2.2.2.2.2.2.1
  let w_16_0 : mxxMat1 := inputs.2.2.2.2.2.2.2.2.2.2.2.1
  let w_18_0 : mxxMat1 := inputs.2.2.2.2.2.2.2.2.2.2.2.2.1
  let w_2_0 : Int := (MxxIR.selectInt ((Int.ofNat i_2)) [(1), (3), (5), (7), (9), (11), (13), (15)])
  let w_4_0 := witness.w_4_0
  let w_6_0 : Int := (Int.ofNat i_2)
  let w_7_0 := witness.w_7_0
  let w_9_0 := witness.w_9_0
  let w_11_0 := witness.w_11_0
  let w_13_0 := witness.w_13_0
  let w_15_0 := witness.w_15_0
  let w_17_0 := witness.w_17_0
  let w_19_0 := witness.w_19_0
  let w_20_0 := witness.w_20_0
  let w_20_1 := witness.w_20_1
  let w_21_0 := witness.w_21_0
  let w_22_0 := witness.w_22_0
  let w_23_0 : mxxMat2 := MxxRuntime.matrixAdd w_21_0 w_22_0
  let w_24_0 := witness.w_24_0
  let w_25_0 := witness.w_25_0
  let w_26_0 : mxxMat2 := MxxRuntime.matrixAdd w_24_0 w_25_0
  let w_27_0 := witness.w_27_0
  let w_27_1 := witness.w_27_1
  let w_28_0 := witness.w_28_0
  let w_29_0 := witness.w_29_0
  let w_30_0 := witness.w_30_0
  let w_31_0 := witness.w_31_0
  let w_32_0 := witness.w_32_0
  let w_32_1 := witness.w_32_1
  let w_33_0 := witness.w_33_0
  let w_34_0 := witness.w_34_0
  let w_35_0 : mxxMat2 := MxxRuntime.matrixAdd w_33_0 w_34_0
  let w_36_0 := witness.w_36_0
  let w_37_0 := witness.w_37_0
  let w_38_0 : mxxMat2 := MxxRuntime.matrixAdd w_36_0 w_37_0
  let w_39_0 := witness.w_39_0
  let w_39_1 := witness.w_39_1
  let w_40_0 := witness.w_40_0
  let w_41_0 : mxxMat1 := MxxRuntime.matrixAdd w_0_0 w_40_0
  let w_43_0 := witness.w_43_0
  let w_44_0 : mxxMat1 := MxxRuntime.matrixAdd w_42_0 w_43_0
  let w_46_0 := witness.w_46_0
  let w_47_0 : mxxMat1 := MxxRuntime.matrixAdd w_45_0 w_46_0
  let w_49_0 := witness.w_49_0
  let w_50_0 : mxxMat1 := MxxRuntime.matrixAdd w_48_0 w_49_0
  scope_1315.constraints_0 backend hashModel params i_0 i_1 i_2 w_3_0 w_5_0 w_8_0 w_10_0 w_12_0 w_14_0 w_16_0 w_18_0 w_4_0 w_6_0 w_7_0 w_9_0 w_11_0 w_13_0 w_15_0 w_17_0 w_19_0 w_20_0 w_20_1 w_21_0 w_22_0 w_24_0 w_25_0 ∧
    scope_1315.constraints_1 backend hashModel params i_0 i_1 i_2 w_1_0 w_2_0 w_20_0 w_20_1 w_23_0 w_26_0 w_27_0 w_27_1 w_28_0 w_29_0 w_30_0 w_31_0 w_32_0 w_32_1 ∧
    scope_1315.constraints_2 backend hashModel params i_0 i_1 i_2 w_32_0 w_32_1 w_33_0 w_34_0 w_35_0 w_36_0 w_37_0 w_38_0 w_39_0 w_39_1 w_40_0 w_43_0 w_46_0 ∧
    scope_1315.constraints_3 w_39_1 w_41_0 w_44_0 w_47_0 w_49_0 w_50_0 outputs

def scope_1315 (backend : MxxRuntime.BackendContext) (hashModel : MxxRuntime.HashModel) (params : Params) (i_0 : Nat) (i_1 : Nat) (i_2 : Nat) (inputs : (scope_1315.InputType)) (outputs : mxxMat1 × mxxMat1 × mxxMat1 × mxxMat1 × Unit) : Prop :=
  ∃ witness : scope_1315.Witness,
    scope_1315.body backend hashModel params i_0 i_1 i_2 inputs outputs witness

abbrev scope_823.constraints_2 (hashModel : MxxRuntime.HashModel) (i_0 : Nat) (w_1_0 : ByteArray) (w_2_0 : Int) (w_0_0 : mxxMat2) (w_23_0 : mxxMat2) (w_24_0 : mxxMat1) (w_26_0 : mxxMat1) (w_28_0 : mxxMat3) (w_29_0 : mxxMat2) (outputs : mxxMat2 × mxxMat2 × Unit) : Prop :=
  (2) ≠ 0 ∧
  MxxRuntime.hashSample (hashModel) ([114, 110, 115, 45, 98, 103, 103, 47, 114, 111, 111, 116, 45, 105, 110, 112, 117, 116, 47, 100, 105, 111, 50, 47, 108, 97, 98, 101, 108, 45, 48]) ([.bytes [109, 101, 109, 98, 101, 114], .integer w_2_0, .bytes [100, 111, 109, 97, 105, 110], .u64Le ((Int.fdiv ((Int.ofNat i_0)) (2))), .bytes [99, 111, 109, 112, 111, 110, 101, 110, 116], .u64Le (2)]) (w_1_0) w_24_0 ∧
  (2) ≠ 0 ∧
  MxxRuntime.hashSample (hashModel) ([114, 110, 115, 45, 98, 103, 103, 47, 114, 111, 111, 116, 45, 105, 110, 112, 117, 116, 47, 100, 105, 111, 50, 47, 108, 97, 98, 101, 108, 45, 48]) ([.bytes [109, 101, 109, 98, 101, 114], .integer w_2_0, .bytes [100, 111, 109, 97, 105, 110], .u64Le ((Int.fdiv ((Int.ofNat i_0)) (2))), .bytes [99, 111, 109, 112, 111, 110, 101, 110, 116], .u64Le (3)]) (w_1_0) w_26_0 ∧
  MxxRuntime.tensorRuns w_0_0 w_28_0 w_29_0 ∧
  outputs = (w_23_0, (w_29_0, ()))

abbrev scope_823.constraints_1 (backend : MxxRuntime.BackendContext) (hashModel : MxxRuntime.HashModel) (i_0 : Nat) (i_3 : Nat) (w_1_0 : ByteArray) (w_2_0 : Int) (w_0_0 : mxxMat2) (w_4_0 : Int) (w_10_0 : mxxMat4) (w_11_0 : mxxMat4) (w_13_0 : mxxMat1) (w_14_0 : mxxMat1) (w_15_0 : mxxMat3) (w_16_0 : mxxMat1) (w_17_0 : mxxMat3) (w_18_0 : mxxMat3) (w_19_0 : mxxMat4) (w_20_0 : mxxMat4) (w_22_0 : mxxMat3) (w_23_0 : mxxMat2) : Prop :=
  MxxRuntime.compactCenteredRebaseRuns 2048 w_10_0 w_11_0 ∧
  (2) ≠ 0 ∧
  MxxRuntime.hashSample (hashModel) ([114, 110, 115, 45, 98, 103, 103, 47, 114, 111, 111, 116, 45, 105, 110, 112, 117, 116, 47, 100, 105, 111, 50, 47, 108, 97, 98, 101, 108, 45, 48]) ([.bytes [109, 101, 109, 98, 101, 114], .integer w_2_0, .bytes [100, 111, 109, 97, 105, 110], .u64Le ((Int.fdiv ((Int.ofNat i_0)) (2))), .bytes [99, 111, 109, 112, 111, 110, 101, 110, 116], .u64Le (1)]) (w_1_0) w_13_0 ∧
  (2) ≠ 0 ∧
  MxxRuntime.hashSample (hashModel) ([114, 110, 115, 45, 98, 103, 103, 47, 114, 111, 111, 116, 45, 105, 110, 112, 117, 116, 47, 100, 105, 111, 50, 47, 111, 110, 101, 45, 112, 114, 105, 118, 97, 116, 101]) ([.bytes [100, 111, 109, 97, 105, 110], .u64Le ((Int.fdiv ((Int.ofNat i_0)) (2))), .bytes [99, 111, 109, 112, 111, 110, 101, 110, 116], .u64Le (2)]) (w_1_0) w_14_0 ∧
  0 ≤ 0 ∧
  0 < 1 ∧
  1 ≤ 1 ∧
  (25) ≠ 0 ∧
  (25) ≠ 0 ∧
  0 ≤ (Int.fmod ((Int.ofNat i_3)) (25)) ∧
  (Int.fmod ((Int.ofNat i_3)) (25)) < (1 + (Int.fmod ((Int.ofNat i_3)) (25))) ∧
  (1 + (Int.fmod ((Int.ofNat i_3)) (25))) ≤ 25 ∧
  MxxRuntime.sliceMatrix w_14_0 0 1 (Int.fmod ((Int.ofNat i_3)) (25)) (1 + (Int.fmod ((Int.ofNat i_3)) (25))) w_15_0 ∧
  (2) ≠ 0 ∧
  MxxRuntime.hashSample (hashModel) ([114, 110, 115, 45, 98, 103, 103, 47, 114, 111, 111, 116, 45, 105, 110, 112, 117, 116, 47, 100, 105, 111, 50, 47, 111, 110, 101, 45, 112, 114, 105, 118, 97, 116, 101]) ([.bytes [100, 111, 109, 97, 105, 110], .u64Le ((Int.fdiv ((Int.ofNat i_0)) (2))), .bytes [99, 111, 109, 112, 111, 110, 101, 110, 116], .u64Le (3)]) (w_1_0) w_16_0 ∧
  0 ≤ 0 ∧
  0 < 1 ∧
  1 ≤ 1 ∧
  (25) ≠ 0 ∧
  (25) ≠ 0 ∧
  0 ≤ (Int.fmod ((Int.ofNat i_3)) (25)) ∧
  (Int.fmod ((Int.ofNat i_3)) (25)) < (1 + (Int.fmod ((Int.ofNat i_3)) (25))) ∧
  (1 + (Int.fmod ((Int.ofNat i_3)) (25))) ≤ 25 ∧
  MxxRuntime.sliceMatrix w_16_0 0 1 (Int.fmod ((Int.ofNat i_3)) (25)) (1 + (Int.fmod ((Int.ofNat i_3)) (25))) w_17_0 ∧
  0 ≤ w_4_0 ∧
  w_4_0 < 2 ∧
  2 = 2 ∧
  MxxRuntime.select w_4_0 [w_15_0, w_17_0] w_18_0 ∧
  MxxRuntime.gadgetDecomposeRuns backend 4096 25 w_18_0 w_19_0 ∧
  MxxRuntime.compactCenteredRebaseRuns 2048 w_19_0 w_20_0 ∧
  MxxRuntime.tensorRuns w_0_0 w_22_0 w_23_0

abbrev scope_823.constraints_0 (backend : MxxRuntime.BackendContext) (hashModel : MxxRuntime.HashModel) (i_0 : Nat) (i_3 : Nat) (w_1_0 : ByteArray) (w_2_0 : Int) (w_3_0 : mxxMat1) (w_4_0 : Int) (w_5_0 : mxxMat1) (w_6_0 : mxxMat3) (w_7_0 : mxxMat1) (w_8_0 : mxxMat3) (w_9_0 : mxxMat3) (w_10_0 : mxxMat4) : Prop :=
  0 ≤ ((Int.ofNat i_3)) ∧
  ((Int.ofNat i_3)) < 50 ∧
  (2) ≠ 0 ∧
  MxxRuntime.hashSample (hashModel) ([114, 110, 115, 45, 98, 103, 103, 47, 114, 111, 111, 116, 45, 105, 110, 112, 117, 116, 47, 100, 105, 111, 50, 47, 108, 97, 98, 101, 108, 45, 48]) ([.bytes [109, 101, 109, 98, 101, 114], .integer w_2_0, .bytes [100, 111, 109, 97, 105, 110], .u64Le ((Int.fdiv ((Int.ofNat i_0)) (2))), .bytes [99, 111, 109, 112, 111, 110, 101, 110, 116], .u64Le (0)]) (w_1_0) w_3_0 ∧
  (25) ≠ 0 ∧
  (2) ≠ 0 ∧
  MxxRuntime.hashSample (hashModel) ([114, 110, 115, 45, 98, 103, 103, 47, 114, 111, 111, 116, 45, 105, 110, 112, 117, 116, 47, 100, 105, 111, 50, 47, 111, 110, 101, 45, 112, 114, 105, 118, 97, 116, 101]) ([.bytes [100, 111, 109, 97, 105, 110], .u64Le ((Int.fdiv ((Int.ofNat i_0)) (2))), .bytes [99, 111, 109, 112, 111, 110, 101, 110, 116], .u64Le (0)]) (w_1_0) w_5_0 ∧
  0 ≤ 0 ∧
  0 < 1 ∧
  1 ≤ 1 ∧
  (25) ≠ 0 ∧
  (25) ≠ 0 ∧
  0 ≤ (Int.fmod ((Int.ofNat i_3)) (25)) ∧
  (Int.fmod ((Int.ofNat i_3)) (25)) < (1 + (Int.fmod ((Int.ofNat i_3)) (25))) ∧
  (1 + (Int.fmod ((Int.ofNat i_3)) (25))) ≤ 25 ∧
  MxxRuntime.sliceMatrix w_5_0 0 1 (Int.fmod ((Int.ofNat i_3)) (25)) (1 + (Int.fmod ((Int.ofNat i_3)) (25))) w_6_0 ∧
  (2) ≠ 0 ∧
  MxxRuntime.hashSample (hashModel) ([114, 110, 115, 45, 98, 103, 103, 47, 114, 111, 111, 116, 45, 105, 110, 112, 117, 116, 47, 100, 105, 111, 50, 47, 111, 110, 101, 45, 112, 114, 105, 118, 97, 116, 101]) ([.bytes [100, 111, 109, 97, 105, 110], .u64Le ((Int.fdiv ((Int.ofNat i_0)) (2))), .bytes [99, 111, 109, 112, 111, 110, 101, 110, 116], .u64Le (1)]) (w_1_0) w_7_0 ∧
  0 ≤ 0 ∧
  0 < 1 ∧
  1 ≤ 1 ∧
  (25) ≠ 0 ∧
  (25) ≠ 0 ∧
  0 ≤ (Int.fmod ((Int.ofNat i_3)) (25)) ∧
  (Int.fmod ((Int.ofNat i_3)) (25)) < (1 + (Int.fmod ((Int.ofNat i_3)) (25))) ∧
  (1 + (Int.fmod ((Int.ofNat i_3)) (25))) ≤ 25 ∧
  MxxRuntime.sliceMatrix w_7_0 0 1 (Int.fmod ((Int.ofNat i_3)) (25)) (1 + (Int.fmod ((Int.ofNat i_3)) (25))) w_8_0 ∧
  0 ≤ w_4_0 ∧
  w_4_0 < 2 ∧
  2 = 2 ∧
  MxxRuntime.select w_4_0 [w_6_0, w_8_0] w_9_0 ∧
  MxxRuntime.gadgetDecomposeRuns backend 4096 25 w_9_0 w_10_0

def scope_823 (backend : MxxRuntime.BackendContext) (hashModel : MxxRuntime.HashModel) (params : Params) (i_0 : Nat) (_ : Nat) (_ : Nat) (i_3 : Nat) (inputs : ByteArray × Int × Unit) (outputs : mxxMat2 × mxxMat2 × Unit) : Prop :=
  let _params := params
  let _backend := backend
  let w_1_0 : ByteArray := inputs.1
  let w_2_0 : Int := inputs.2.1
  let w_0_0 : mxxMat2 := (MxxRuntime.unitRow ((Int.ofNat i_3)) : mxxMat2)
  ∃ (w_3_0 : mxxMat1),
    let w_4_0 : Int := (Int.fdiv ((Int.ofNat i_3)) (25))
    ∃ (w_5_0 : mxxMat1),
      ∃ (w_6_0 : mxxMat3),
        ∃ (w_7_0 : mxxMat1),
          ∃ (w_8_0 : mxxMat3),
            ∃ (w_9_0 : mxxMat3),
              ∃ (w_10_0 : mxxMat4),
                ∃ (w_11_0 : mxxMat4),
                  let w_12_0 : mxxMat3 := MxxRuntime.matrixMul w_3_0 w_11_0
                  ∃ (w_13_0 : mxxMat1),
                    ∃ (w_14_0 : mxxMat1),
                      ∃ (w_15_0 : mxxMat3),
                        ∃ (w_16_0 : mxxMat1),
                          ∃ (w_17_0 : mxxMat3),
                            ∃ (w_18_0 : mxxMat3),
                              ∃ (w_19_0 : mxxMat4),
                                ∃ (w_20_0 : mxxMat4),
                                  let w_21_0 : mxxMat3 := MxxRuntime.matrixMul w_13_0 w_20_0
                                  let w_22_0 : mxxMat3 := MxxRuntime.matrixAdd w_12_0 w_21_0
                                  ∃ (w_23_0 : mxxMat2),
                                    ∃ (w_24_0 : mxxMat1),
                                      let w_25_0 : mxxMat3 := MxxRuntime.matrixMul w_24_0 w_11_0
                                      ∃ (w_26_0 : mxxMat1),
                                        let w_27_0 : mxxMat3 := MxxRuntime.matrixMul w_26_0 w_20_0
                                        let w_28_0 : mxxMat3 := MxxRuntime.matrixAdd w_25_0 w_27_0
                                        ∃ (w_29_0 : mxxMat2),
                                          scope_823.constraints_0 backend hashModel i_0 i_3 w_1_0 w_2_0 w_3_0 w_4_0 w_5_0 w_6_0 w_7_0 w_8_0 w_9_0 w_10_0 ∧
    scope_823.constraints_1 backend hashModel i_0 i_3 w_1_0 w_2_0 w_0_0 w_4_0 w_10_0 w_11_0 w_13_0 w_14_0 w_15_0 w_16_0 w_17_0 w_18_0 w_19_0 w_20_0 w_22_0 w_23_0 ∧
    scope_823.constraints_2 hashModel i_0 w_1_0 w_2_0 w_0_0 w_23_0 w_24_0 w_26_0 w_28_0 w_29_0 outputs

abbrev scope_1548.constraints_0 (w_1_0 : Fin 50 → mxxMat2) (w_8_0 : Fin 50 → mxxMat2) (w_4_0 : Int) (w_5_0 : mxxMat2) (w_6_0 : mxxMat2) (w_9_0 : mxxMat2) (w_10_0 : mxxMat2) (outputs : mxxMat2 × mxxMat2 × Unit) : Prop :=
  0 ≤ w_4_0 ∧
  w_4_0 < 50 ∧
  MxxRuntime.familyGetDynamic w_1_0 w_4_0 w_5_0 ∧
  0 ≤ w_4_0 ∧
  w_4_0 < 50 ∧
  MxxRuntime.familyGetDynamic w_8_0 w_4_0 w_9_0 ∧
  outputs = (w_6_0, (w_10_0, ()))

def scope_1548 (backend : MxxRuntime.BackendContext) (_ : MxxRuntime.HashModel) (params : Params) (_ : Nat) (_ : Nat) (_ : Nat) (i_3 : Nat) (inputs : mxxMat2 × mxxMat2 × (Fin 50 → mxxMat2) × (Fin 50 → mxxMat2) × Unit) (outputs : mxxMat2 × mxxMat2 × Unit) : Prop :=
  let _params := params
  let _backend := backend
  let w_0_0 : mxxMat2 := inputs.1
  let w_7_0 : mxxMat2 := inputs.2.1
  let w_1_0 : Fin 50 → mxxMat2 := inputs.2.2.1
  let w_8_0 : Fin 50 → mxxMat2 := inputs.2.2.2.1
  let w_2_0 : Int := (Int.ofNat i_3)
  let w_3_0 : Int := 2
  let w_4_0 : Int := (w_2_0 + w_3_0)
  ∃ (w_5_0 : mxxMat2),
    let w_6_0 : mxxMat2 := MxxRuntime.matrixAdd w_0_0 w_5_0
    ∃ (w_9_0 : mxxMat2),
      let w_10_0 : mxxMat2 := MxxRuntime.matrixAdd w_7_0 w_9_0
      scope_1548.constraints_0 w_1_0 w_8_0 w_4_0 w_5_0 w_6_0 w_9_0 w_10_0 outputs

abbrev scope_824.constraints_3 (w_0_0 : mxxMat2) (w_18_0 : mxxMat4) (w_19_0 : mxxMat4) (w_21_0 : mxxMat3) (w_22_0 : mxxMat2) (w_27_0 : mxxMat3) (w_28_0 : mxxMat2) (outputs : mxxMat2 × mxxMat2 × Unit) : Prop :=
  MxxRuntime.compactCenteredRebaseRuns 2048 w_18_0 w_19_0 ∧
  MxxRuntime.tensorRuns w_0_0 w_21_0 w_22_0 ∧
  MxxRuntime.tensorRuns w_0_0 w_27_0 w_28_0 ∧
  outputs = (w_22_0, (w_28_0, ()))

abbrev scope_824.constraints_2 (backend : MxxRuntime.BackendContext) (i_3 : Nat) (w_13_0 : mxxMat1) (w_15_0 : mxxMat1) (w_2_0 : Int) (w_5_0 : mxxMat3) (w_6_0 : mxxMat1) (w_7_0 : mxxMat3) (w_8_0 : mxxMat3) (w_9_0 : mxxMat4) (w_10_0 : mxxMat4) (w_14_0 : mxxMat3) (w_16_0 : mxxMat3) (w_17_0 : mxxMat3) (w_18_0 : mxxMat4) : Prop :=
  (Int.fmod ((Int.ofNat i_3)) (25)) < (1 + (Int.fmod ((Int.ofNat i_3)) (25))) ∧
  (1 + (Int.fmod ((Int.ofNat i_3)) (25))) ≤ 25 ∧
  MxxRuntime.sliceMatrix w_6_0 0 1 (Int.fmod ((Int.ofNat i_3)) (25)) (1 + (Int.fmod ((Int.ofNat i_3)) (25))) w_7_0 ∧
  0 ≤ w_2_0 ∧
  w_2_0 < 2 ∧
  2 = 2 ∧
  MxxRuntime.select w_2_0 [w_5_0, w_7_0] w_8_0 ∧
  MxxRuntime.gadgetDecomposeRuns backend 4096 25 w_8_0 w_9_0 ∧
  MxxRuntime.compactCenteredRebaseRuns 2048 w_9_0 w_10_0 ∧
  0 ≤ 0 ∧
  0 < 1 ∧
  1 ≤ 1 ∧
  (25) ≠ 0 ∧
  (25) ≠ 0 ∧
  0 ≤ (Int.fmod ((Int.ofNat i_3)) (25)) ∧
  (Int.fmod ((Int.ofNat i_3)) (25)) < (1 + (Int.fmod ((Int.ofNat i_3)) (25))) ∧
  (1 + (Int.fmod ((Int.ofNat i_3)) (25))) ≤ 25 ∧
  MxxRuntime.sliceMatrix w_13_0 0 1 (Int.fmod ((Int.ofNat i_3)) (25)) (1 + (Int.fmod ((Int.ofNat i_3)) (25))) w_14_0 ∧
  0 ≤ 0 ∧
  0 < 1 ∧
  1 ≤ 1 ∧
  (25) ≠ 0 ∧
  (25) ≠ 0 ∧
  0 ≤ (Int.fmod ((Int.ofNat i_3)) (25)) ∧
  (Int.fmod ((Int.ofNat i_3)) (25)) < (1 + (Int.fmod ((Int.ofNat i_3)) (25))) ∧
  (1 + (Int.fmod ((Int.ofNat i_3)) (25))) ≤ 25 ∧
  MxxRuntime.sliceMatrix w_15_0 0 1 (Int.fmod ((Int.ofNat i_3)) (25)) (1 + (Int.fmod ((Int.ofNat i_3)) (25))) w_16_0 ∧
  0 ≤ w_2_0 ∧
  w_2_0 < 2 ∧
  2 = 2 ∧
  MxxRuntime.select w_2_0 [w_14_0, w_16_0] w_17_0 ∧
  MxxRuntime.gadgetDecomposeRuns backend 4096 25 w_17_0 w_18_0

abbrev scope_824.constraints_1 (hashModel : MxxRuntime.HashModel) (i_0 : Nat) (i_1 : Nat) (i_2 : Nat) (i_3 : Nat) (w_3_0 : ByteArray) (w_4_0 : mxxMat1) (w_5_0 : mxxMat3) (w_6_0 : mxxMat1) : Prop :=
  (Int.fmod ((Int.ofNat i_3)) (25)) < (1 + (Int.fmod ((Int.ofNat i_3)) (25))) ∧
  (1 + (Int.fmod ((Int.ofNat i_3)) (25))) ≤ 25 ∧
  MxxRuntime.sliceMatrix w_4_0 0 1 (Int.fmod ((Int.ofNat i_3)) (25)) (1 + (Int.fmod ((Int.ofNat i_3)) (25))) w_5_0 ∧
  (5500) ≠ 0 ∧
  (5500) ≠ 0 ∧
  (5) ≠ 0 ∧
  (25) ≠ 0 ∧
  (5500) ≠ 0 ∧
  (5) ≠ 0 ∧
  (5500) ≠ 0 ∧
  (5) ≠ 0 ∧
  (25) ≠ 0 ∧
  (44000) ≠ 0 ∧
  (5500) ≠ 0 ∧
  (5500) ≠ 0 ∧
  (5) ≠ 0 ∧
  (25) ≠ 0 ∧
  (5500) ≠ 0 ∧
  (5) ≠ 0 ∧
  (5500) ≠ 0 ∧
  (5) ≠ 0 ∧
  (25) ≠ 0 ∧
  (44000) ≠ 0 ∧
  (2) ≠ 0 ∧
  (2) ≠ 0 ∧
  MxxRuntime.hashSample (hashModel) ([114, 110, 115, 45, 98, 103, 103, 47, 114, 104, 115, 47, 82, 104, 115, 73, 100, 40, 53, 41, 47, 48, 47, 49]) ([.bytes [112, 97, 114, 97, 109, 101, 116, 101, 114, 115], .decimal (mxxNat4), .bytes [112, 114, 111, 103, 114, 97, 109], .decimal (mxxNat6), .bytes [109, 101, 109, 98, 101, 114], .integer (((2 * (Int.fdiv ((((((1 + (Int.ofNat i_2)) + (5000 * (Int.fdiv (44000) (5500)))) + ((125 * (Int.fdiv (44000) (5500))) * (Int.fdiv ((Int.fdiv ((Int.ofNat i_1)) (5))) (25)))) + ((25 * (Int.fdiv (44000) (5500))) * (Int.fmod ((Int.ofNat i_1)) (5)))) + ((Int.fdiv (44000) (5500)) * (Int.fmod ((Int.fdiv ((Int.ofNat i_1)) (5))) (25))))) (44000))) + (2 * (Int.fmod ((((((1 + (Int.ofNat i_2)) + (5000 * (Int.fdiv (44000) (5500)))) + ((125 * (Int.fdiv (44000) (5500))) * (Int.fdiv ((Int.fdiv ((Int.ofNat i_1)) (5))) (25)))) + ((25 * (Int.fdiv (44000) (5500))) * (Int.fmod ((Int.ofNat i_1)) (5)))) + ((Int.fdiv (44000) (5500)) * (Int.fmod ((Int.fdiv ((Int.ofNat i_1)) (5))) (25))))) (44000))))), .bytes [100, 111, 109, 97, 105, 110], .u64Le ((Int.fdiv ((Int.ofNat i_0)) (2))), .u64Le ((Int.fmod ((Int.ofNat i_0)) (2))), .bytes [99, 111, 109, 112, 111, 110, 101, 110, 116], .u64Le (1)]) (w_3_0) w_6_0 ∧
  0 ≤ 0 ∧
  0 < 1 ∧
  1 ≤ 1 ∧
  (25) ≠ 0 ∧
  (25) ≠ 0 ∧
  0 ≤ (Int.fmod ((Int.ofNat i_3)) (25))

abbrev scope_824.constraints_0 (hashModel : MxxRuntime.HashModel) (i_0 : Nat) (i_1 : Nat) (i_2 : Nat) (i_3 : Nat) (w_3_0 : ByteArray) (w_4_0 : mxxMat1) : Prop :=
  0 ≤ ((Int.ofNat i_3)) ∧
  ((Int.ofNat i_3)) < 50 ∧
  (25) ≠ 0 ∧
  (5500) ≠ 0 ∧
  (5500) ≠ 0 ∧
  (5) ≠ 0 ∧
  (25) ≠ 0 ∧
  (5500) ≠ 0 ∧
  (5) ≠ 0 ∧
  (5500) ≠ 0 ∧
  (5) ≠ 0 ∧
  (25) ≠ 0 ∧
  (44000) ≠ 0 ∧
  (5500) ≠ 0 ∧
  (5500) ≠ 0 ∧
  (5) ≠ 0 ∧
  (25) ≠ 0 ∧
  (5500) ≠ 0 ∧
  (5) ≠ 0 ∧
  (5500) ≠ 0 ∧
  (5) ≠ 0 ∧
  (25) ≠ 0 ∧
  (44000) ≠ 0 ∧
  (2) ≠ 0 ∧
  (2) ≠ 0 ∧
  MxxRuntime.hashSample (hashModel) ([114, 110, 115, 45, 98, 103, 103, 47, 114, 104, 115, 47, 82, 104, 115, 73, 100, 40, 53, 41, 47, 48, 47, 49]) ([.bytes [112, 97, 114, 97, 109, 101, 116, 101, 114, 115], .decimal (mxxNat4), .bytes [112, 114, 111, 103, 114, 97, 109], .decimal (mxxNat6), .bytes [109, 101, 109, 98, 101, 114], .integer (((2 * (Int.fdiv ((((((1 + (Int.ofNat i_2)) + (5000 * (Int.fdiv (44000) (5500)))) + ((125 * (Int.fdiv (44000) (5500))) * (Int.fdiv ((Int.fdiv ((Int.ofNat i_1)) (5))) (25)))) + ((25 * (Int.fdiv (44000) (5500))) * (Int.fmod ((Int.ofNat i_1)) (5)))) + ((Int.fdiv (44000) (5500)) * (Int.fmod ((Int.fdiv ((Int.ofNat i_1)) (5))) (25))))) (44000))) + (2 * (Int.fmod ((((((1 + (Int.ofNat i_2)) + (5000 * (Int.fdiv (44000) (5500)))) + ((125 * (Int.fdiv (44000) (5500))) * (Int.fdiv ((Int.fdiv ((Int.ofNat i_1)) (5))) (25)))) + ((25 * (Int.fdiv (44000) (5500))) * (Int.fmod ((Int.ofNat i_1)) (5)))) + ((Int.fdiv (44000) (5500)) * (Int.fmod ((Int.fdiv ((Int.ofNat i_1)) (5))) (25))))) (44000))))), .bytes [100, 111, 109, 97, 105, 110], .u64Le ((Int.fdiv ((Int.ofNat i_0)) (2))), .u64Le ((Int.fmod ((Int.ofNat i_0)) (2))), .bytes [99, 111, 109, 112, 111, 110, 101, 110, 116], .u64Le (0)]) (w_3_0) w_4_0 ∧
  0 ≤ 0 ∧
  0 < 1 ∧
  1 ≤ 1 ∧
  (25) ≠ 0 ∧
  (25) ≠ 0 ∧
  0 ≤ (Int.fmod ((Int.ofNat i_3)) (25))

def scope_824 (backend : MxxRuntime.BackendContext) (hashModel : MxxRuntime.HashModel) (params : Params) (i_0 : Nat) (i_1 : Nat) (i_2 : Nat) (i_3 : Nat) (inputs : mxxMat1 × ByteArray × mxxMat1 × mxxMat1 × mxxMat1 × mxxMat1 × mxxMat1 × Unit) (outputs : mxxMat2 × mxxMat2 × Unit) : Prop :=
  let _params := params
  let _backend := backend
  let w_1_0 : mxxMat1 := inputs.1
  let w_3_0 : ByteArray := inputs.2.1
  let w_12_0 : mxxMat1 := inputs.2.2.1
  let w_13_0 : mxxMat1 := inputs.2.2.2.1
  let w_15_0 : mxxMat1 := inputs.2.2.2.2.1
  let w_23_0 : mxxMat1 := inputs.2.2.2.2.2.1
  let w_25_0 : mxxMat1 := inputs.2.2.2.2.2.2.1
  let w_0_0 : mxxMat2 := (MxxRuntime.unitRow ((Int.ofNat i_3)) : mxxMat2)
  let w_2_0 : Int := (Int.fdiv ((Int.ofNat i_3)) (25))
  ∃ (w_4_0 : mxxMat1),
    ∃ (w_5_0 : mxxMat3),
      ∃ (w_6_0 : mxxMat1),
        ∃ (w_7_0 : mxxMat3),
          ∃ (w_8_0 : mxxMat3),
            ∃ (w_9_0 : mxxMat4),
              ∃ (w_10_0 : mxxMat4),
                let w_11_0 : mxxMat3 := MxxRuntime.matrixMul w_1_0 w_10_0
                ∃ (w_14_0 : mxxMat3),
                  ∃ (w_16_0 : mxxMat3),
                    ∃ (w_17_0 : mxxMat3),
                      ∃ (w_18_0 : mxxMat4),
                        ∃ (w_19_0 : mxxMat4),
                          let w_20_0 : mxxMat3 := MxxRuntime.matrixMul w_12_0 w_19_0
                          let w_21_0 : mxxMat3 := MxxRuntime.matrixAdd w_11_0 w_20_0
                          ∃ (w_22_0 : mxxMat2),
                            let w_24_0 : mxxMat3 := MxxRuntime.matrixMul w_23_0 w_10_0
                            let w_26_0 : mxxMat3 := MxxRuntime.matrixMul w_25_0 w_19_0
                            let w_27_0 : mxxMat3 := MxxRuntime.matrixAdd w_24_0 w_26_0
                            ∃ (w_28_0 : mxxMat2),
                              scope_824.constraints_0 hashModel i_0 i_1 i_2 i_3 w_3_0 w_4_0 ∧
    scope_824.constraints_1 hashModel i_0 i_1 i_2 i_3 w_3_0 w_4_0 w_5_0 w_6_0 ∧
    scope_824.constraints_2 backend i_3 w_13_0 w_15_0 w_2_0 w_5_0 w_6_0 w_7_0 w_8_0 w_9_0 w_10_0 w_14_0 w_16_0 w_17_0 w_18_0 ∧
    scope_824.constraints_3 w_0_0 w_18_0 w_19_0 w_21_0 w_22_0 w_27_0 w_28_0 outputs

abbrev scope_1549.constraints_0 (w_1_0 : Fin 50 → mxxMat2) (w_8_0 : Fin 50 → mxxMat2) (w_4_0 : Int) (w_5_0 : mxxMat2) (w_6_0 : mxxMat2) (w_9_0 : mxxMat2) (w_10_0 : mxxMat2) (outputs : mxxMat2 × mxxMat2 × Unit) : Prop :=
  0 ≤ w_4_0 ∧
  w_4_0 < 50 ∧
  MxxRuntime.familyGetDynamic w_1_0 w_4_0 w_5_0 ∧
  0 ≤ w_4_0 ∧
  w_4_0 < 50 ∧
  MxxRuntime.familyGetDynamic w_8_0 w_4_0 w_9_0 ∧
  outputs = (w_6_0, (w_10_0, ()))

def scope_1549 (backend : MxxRuntime.BackendContext) (_ : MxxRuntime.HashModel) (params : Params) (_ : Nat) (_ : Nat) (_ : Nat) (i_3 : Nat) (inputs : mxxMat2 × mxxMat2 × (Fin 50 → mxxMat2) × (Fin 50 → mxxMat2) × Unit) (outputs : mxxMat2 × mxxMat2 × Unit) : Prop :=
  let _params := params
  let _backend := backend
  let w_0_0 : mxxMat2 := inputs.1
  let w_7_0 : mxxMat2 := inputs.2.1
  let w_1_0 : Fin 50 → mxxMat2 := inputs.2.2.1
  let w_8_0 : Fin 50 → mxxMat2 := inputs.2.2.2.1
  let w_2_0 : Int := (Int.ofNat i_3)
  let w_3_0 : Int := 2
  let w_4_0 : Int := (w_2_0 + w_3_0)
  ∃ (w_5_0 : mxxMat2),
    let w_6_0 : mxxMat2 := MxxRuntime.matrixAdd w_0_0 w_5_0
    ∃ (w_9_0 : mxxMat2),
      let w_10_0 : mxxMat2 := MxxRuntime.matrixAdd w_7_0 w_9_0
      scope_1549.constraints_0 w_1_0 w_8_0 w_4_0 w_5_0 w_6_0 w_9_0 w_10_0 outputs

abbrev scope_933.constraints_2 (hashModel : MxxRuntime.HashModel) (i_0 : Nat) (w_1_0 : ByteArray) (w_2_0 : Int) (w_0_0 : mxxMat2) (w_23_0 : mxxMat2) (w_24_0 : mxxMat1) (w_26_0 : mxxMat1) (w_28_0 : mxxMat3) (w_29_0 : mxxMat2) (outputs : mxxMat2 × mxxMat2 × Unit) : Prop :=
  (2) ≠ 0 ∧
  MxxRuntime.hashSample (hashModel) ([114, 110, 115, 45, 98, 103, 103, 47, 114, 111, 111, 116, 45, 105, 110, 112, 117, 116, 47, 100, 105, 111, 50, 47, 108, 97, 98, 101, 108, 45, 48]) ([.bytes [109, 101, 109, 98, 101, 114], .integer w_2_0, .bytes [100, 111, 109, 97, 105, 110], .u64Le ((Int.fdiv ((Int.ofNat i_0)) (2))), .bytes [99, 111, 109, 112, 111, 110, 101, 110, 116], .u64Le (2)]) (w_1_0) w_24_0 ∧
  (2) ≠ 0 ∧
  MxxRuntime.hashSample (hashModel) ([114, 110, 115, 45, 98, 103, 103, 47, 114, 111, 111, 116, 45, 105, 110, 112, 117, 116, 47, 100, 105, 111, 50, 47, 108, 97, 98, 101, 108, 45, 48]) ([.bytes [109, 101, 109, 98, 101, 114], .integer w_2_0, .bytes [100, 111, 109, 97, 105, 110], .u64Le ((Int.fdiv ((Int.ofNat i_0)) (2))), .bytes [99, 111, 109, 112, 111, 110, 101, 110, 116], .u64Le (3)]) (w_1_0) w_26_0 ∧
  MxxRuntime.tensorRuns w_0_0 w_28_0 w_29_0 ∧
  outputs = (w_23_0, (w_29_0, ()))

abbrev scope_933.constraints_1 (backend : MxxRuntime.BackendContext) (hashModel : MxxRuntime.HashModel) (i_0 : Nat) (i_4 : Nat) (w_1_0 : ByteArray) (w_2_0 : Int) (w_0_0 : mxxMat2) (w_4_0 : Int) (w_10_0 : mxxMat4) (w_11_0 : mxxMat4) (w_13_0 : mxxMat1) (w_14_0 : mxxMat1) (w_15_0 : mxxMat3) (w_16_0 : mxxMat1) (w_17_0 : mxxMat3) (w_18_0 : mxxMat3) (w_19_0 : mxxMat4) (w_20_0 : mxxMat4) (w_22_0 : mxxMat3) (w_23_0 : mxxMat2) : Prop :=
  MxxRuntime.compactCenteredRebaseRuns 2048 w_10_0 w_11_0 ∧
  (2) ≠ 0 ∧
  MxxRuntime.hashSample (hashModel) ([114, 110, 115, 45, 98, 103, 103, 47, 114, 111, 111, 116, 45, 105, 110, 112, 117, 116, 47, 100, 105, 111, 50, 47, 108, 97, 98, 101, 108, 45, 48]) ([.bytes [109, 101, 109, 98, 101, 114], .integer w_2_0, .bytes [100, 111, 109, 97, 105, 110], .u64Le ((Int.fdiv ((Int.ofNat i_0)) (2))), .bytes [99, 111, 109, 112, 111, 110, 101, 110, 116], .u64Le (1)]) (w_1_0) w_13_0 ∧
  (2) ≠ 0 ∧
  MxxRuntime.hashSample (hashModel) ([114, 110, 115, 45, 98, 103, 103, 47, 114, 111, 111, 116, 45, 105, 110, 112, 117, 116, 47, 100, 105, 111, 50, 47, 111, 110, 101, 45, 112, 114, 105, 118, 97, 116, 101]) ([.bytes [100, 111, 109, 97, 105, 110], .u64Le ((Int.fdiv ((Int.ofNat i_0)) (2))), .bytes [99, 111, 109, 112, 111, 110, 101, 110, 116], .u64Le (2)]) (w_1_0) w_14_0 ∧
  0 ≤ 0 ∧
  0 < 1 ∧
  1 ≤ 1 ∧
  (25) ≠ 0 ∧
  (25) ≠ 0 ∧
  0 ≤ (Int.fmod ((Int.ofNat i_4)) (25)) ∧
  (Int.fmod ((Int.ofNat i_4)) (25)) < (1 + (Int.fmod ((Int.ofNat i_4)) (25))) ∧
  (1 + (Int.fmod ((Int.ofNat i_4)) (25))) ≤ 25 ∧
  MxxRuntime.sliceMatrix w_14_0 0 1 (Int.fmod ((Int.ofNat i_4)) (25)) (1 + (Int.fmod ((Int.ofNat i_4)) (25))) w_15_0 ∧
  (2) ≠ 0 ∧
  MxxRuntime.hashSample (hashModel) ([114, 110, 115, 45, 98, 103, 103, 47, 114, 111, 111, 116, 45, 105, 110, 112, 117, 116, 47, 100, 105, 111, 50, 47, 111, 110, 101, 45, 112, 114, 105, 118, 97, 116, 101]) ([.bytes [100, 111, 109, 97, 105, 110], .u64Le ((Int.fdiv ((Int.ofNat i_0)) (2))), .bytes [99, 111, 109, 112, 111, 110, 101, 110, 116], .u64Le (3)]) (w_1_0) w_16_0 ∧
  0 ≤ 0 ∧
  0 < 1 ∧
  1 ≤ 1 ∧
  (25) ≠ 0 ∧
  (25) ≠ 0 ∧
  0 ≤ (Int.fmod ((Int.ofNat i_4)) (25)) ∧
  (Int.fmod ((Int.ofNat i_4)) (25)) < (1 + (Int.fmod ((Int.ofNat i_4)) (25))) ∧
  (1 + (Int.fmod ((Int.ofNat i_4)) (25))) ≤ 25 ∧
  MxxRuntime.sliceMatrix w_16_0 0 1 (Int.fmod ((Int.ofNat i_4)) (25)) (1 + (Int.fmod ((Int.ofNat i_4)) (25))) w_17_0 ∧
  0 ≤ w_4_0 ∧
  w_4_0 < 2 ∧
  2 = 2 ∧
  MxxRuntime.select w_4_0 [w_15_0, w_17_0] w_18_0 ∧
  MxxRuntime.gadgetDecomposeRuns backend 4096 25 w_18_0 w_19_0 ∧
  MxxRuntime.compactCenteredRebaseRuns 2048 w_19_0 w_20_0 ∧
  MxxRuntime.tensorRuns w_0_0 w_22_0 w_23_0

abbrev scope_933.constraints_0 (backend : MxxRuntime.BackendContext) (hashModel : MxxRuntime.HashModel) (i_0 : Nat) (i_4 : Nat) (w_1_0 : ByteArray) (w_2_0 : Int) (w_3_0 : mxxMat1) (w_4_0 : Int) (w_5_0 : mxxMat1) (w_6_0 : mxxMat3) (w_7_0 : mxxMat1) (w_8_0 : mxxMat3) (w_9_0 : mxxMat3) (w_10_0 : mxxMat4) : Prop :=
  0 ≤ ((Int.ofNat i_4)) ∧
  ((Int.ofNat i_4)) < 50 ∧
  (2) ≠ 0 ∧
  MxxRuntime.hashSample (hashModel) ([114, 110, 115, 45, 98, 103, 103, 47, 114, 111, 111, 116, 45, 105, 110, 112, 117, 116, 47, 100, 105, 111, 50, 47, 108, 97, 98, 101, 108, 45, 48]) ([.bytes [109, 101, 109, 98, 101, 114], .integer w_2_0, .bytes [100, 111, 109, 97, 105, 110], .u64Le ((Int.fdiv ((Int.ofNat i_0)) (2))), .bytes [99, 111, 109, 112, 111, 110, 101, 110, 116], .u64Le (0)]) (w_1_0) w_3_0 ∧
  (25) ≠ 0 ∧
  (2) ≠ 0 ∧
  MxxRuntime.hashSample (hashModel) ([114, 110, 115, 45, 98, 103, 103, 47, 114, 111, 111, 116, 45, 105, 110, 112, 117, 116, 47, 100, 105, 111, 50, 47, 111, 110, 101, 45, 112, 114, 105, 118, 97, 116, 101]) ([.bytes [100, 111, 109, 97, 105, 110], .u64Le ((Int.fdiv ((Int.ofNat i_0)) (2))), .bytes [99, 111, 109, 112, 111, 110, 101, 110, 116], .u64Le (0)]) (w_1_0) w_5_0 ∧
  0 ≤ 0 ∧
  0 < 1 ∧
  1 ≤ 1 ∧
  (25) ≠ 0 ∧
  (25) ≠ 0 ∧
  0 ≤ (Int.fmod ((Int.ofNat i_4)) (25)) ∧
  (Int.fmod ((Int.ofNat i_4)) (25)) < (1 + (Int.fmod ((Int.ofNat i_4)) (25))) ∧
  (1 + (Int.fmod ((Int.ofNat i_4)) (25))) ≤ 25 ∧
  MxxRuntime.sliceMatrix w_5_0 0 1 (Int.fmod ((Int.ofNat i_4)) (25)) (1 + (Int.fmod ((Int.ofNat i_4)) (25))) w_6_0 ∧
  (2) ≠ 0 ∧
  MxxRuntime.hashSample (hashModel) ([114, 110, 115, 45, 98, 103, 103, 47, 114, 111, 111, 116, 45, 105, 110, 112, 117, 116, 47, 100, 105, 111, 50, 47, 111, 110, 101, 45, 112, 114, 105, 118, 97, 116, 101]) ([.bytes [100, 111, 109, 97, 105, 110], .u64Le ((Int.fdiv ((Int.ofNat i_0)) (2))), .bytes [99, 111, 109, 112, 111, 110, 101, 110, 116], .u64Le (1)]) (w_1_0) w_7_0 ∧
  0 ≤ 0 ∧
  0 < 1 ∧
  1 ≤ 1 ∧
  (25) ≠ 0 ∧
  (25) ≠ 0 ∧
  0 ≤ (Int.fmod ((Int.ofNat i_4)) (25)) ∧
  (Int.fmod ((Int.ofNat i_4)) (25)) < (1 + (Int.fmod ((Int.ofNat i_4)) (25))) ∧
  (1 + (Int.fmod ((Int.ofNat i_4)) (25))) ≤ 25 ∧
  MxxRuntime.sliceMatrix w_7_0 0 1 (Int.fmod ((Int.ofNat i_4)) (25)) (1 + (Int.fmod ((Int.ofNat i_4)) (25))) w_8_0 ∧
  0 ≤ w_4_0 ∧
  w_4_0 < 2 ∧
  2 = 2 ∧
  MxxRuntime.select w_4_0 [w_6_0, w_8_0] w_9_0 ∧
  MxxRuntime.gadgetDecomposeRuns backend 4096 25 w_9_0 w_10_0

def scope_933 (backend : MxxRuntime.BackendContext) (hashModel : MxxRuntime.HashModel) (params : Params) (i_0 : Nat) (_ : Nat) (_ : Nat) (_ : Nat) (i_4 : Nat) (inputs : ByteArray × Int × Unit) (outputs : mxxMat2 × mxxMat2 × Unit) : Prop :=
  let _params := params
  let _backend := backend
  let w_1_0 : ByteArray := inputs.1
  let w_2_0 : Int := inputs.2.1
  let w_0_0 : mxxMat2 := (MxxRuntime.unitRow ((Int.ofNat i_4)) : mxxMat2)
  ∃ (w_3_0 : mxxMat1),
    let w_4_0 : Int := (Int.fdiv ((Int.ofNat i_4)) (25))
    ∃ (w_5_0 : mxxMat1),
      ∃ (w_6_0 : mxxMat3),
        ∃ (w_7_0 : mxxMat1),
          ∃ (w_8_0 : mxxMat3),
            ∃ (w_9_0 : mxxMat3),
              ∃ (w_10_0 : mxxMat4),
                ∃ (w_11_0 : mxxMat4),
                  let w_12_0 : mxxMat3 := MxxRuntime.matrixMul w_3_0 w_11_0
                  ∃ (w_13_0 : mxxMat1),
                    ∃ (w_14_0 : mxxMat1),
                      ∃ (w_15_0 : mxxMat3),
                        ∃ (w_16_0 : mxxMat1),
                          ∃ (w_17_0 : mxxMat3),
                            ∃ (w_18_0 : mxxMat3),
                              ∃ (w_19_0 : mxxMat4),
                                ∃ (w_20_0 : mxxMat4),
                                  let w_21_0 : mxxMat3 := MxxRuntime.matrixMul w_13_0 w_20_0
                                  let w_22_0 : mxxMat3 := MxxRuntime.matrixAdd w_12_0 w_21_0
                                  ∃ (w_23_0 : mxxMat2),
                                    ∃ (w_24_0 : mxxMat1),
                                      let w_25_0 : mxxMat3 := MxxRuntime.matrixMul w_24_0 w_11_0
                                      ∃ (w_26_0 : mxxMat1),
                                        let w_27_0 : mxxMat3 := MxxRuntime.matrixMul w_26_0 w_20_0
                                        let w_28_0 : mxxMat3 := MxxRuntime.matrixAdd w_25_0 w_27_0
                                        ∃ (w_29_0 : mxxMat2),
                                          scope_933.constraints_0 backend hashModel i_0 i_4 w_1_0 w_2_0 w_3_0 w_4_0 w_5_0 w_6_0 w_7_0 w_8_0 w_9_0 w_10_0 ∧
    scope_933.constraints_1 backend hashModel i_0 i_4 w_1_0 w_2_0 w_0_0 w_4_0 w_10_0 w_11_0 w_13_0 w_14_0 w_15_0 w_16_0 w_17_0 w_18_0 w_19_0 w_20_0 w_22_0 w_23_0 ∧
    scope_933.constraints_2 hashModel i_0 w_1_0 w_2_0 w_0_0 w_23_0 w_24_0 w_26_0 w_28_0 w_29_0 outputs

abbrev scope_1661.constraints_0 (w_1_0 : Fin 50 → mxxMat2) (w_8_0 : Fin 50 → mxxMat2) (w_4_0 : Int) (w_5_0 : mxxMat2) (w_6_0 : mxxMat2) (w_9_0 : mxxMat2) (w_10_0 : mxxMat2) (outputs : mxxMat2 × mxxMat2 × Unit) : Prop :=
  0 ≤ w_4_0 ∧
  w_4_0 < 50 ∧
  MxxRuntime.familyGetDynamic w_1_0 w_4_0 w_5_0 ∧
  0 ≤ w_4_0 ∧
  w_4_0 < 50 ∧
  MxxRuntime.familyGetDynamic w_8_0 w_4_0 w_9_0 ∧
  outputs = (w_6_0, (w_10_0, ()))

def scope_1661 (backend : MxxRuntime.BackendContext) (_ : MxxRuntime.HashModel) (params : Params) (_ : Nat) (_ : Nat) (_ : Nat) (_ : Nat) (i_4 : Nat) (inputs : mxxMat2 × mxxMat2 × (Fin 50 → mxxMat2) × (Fin 50 → mxxMat2) × Unit) (outputs : mxxMat2 × mxxMat2 × Unit) : Prop :=
  let _params := params
  let _backend := backend
  let w_0_0 : mxxMat2 := inputs.1
  let w_7_0 : mxxMat2 := inputs.2.1
  let w_1_0 : Fin 50 → mxxMat2 := inputs.2.2.1
  let w_8_0 : Fin 50 → mxxMat2 := inputs.2.2.2.1
  let w_2_0 : Int := (Int.ofNat i_4)
  let w_3_0 : Int := 2
  let w_4_0 : Int := (w_2_0 + w_3_0)
  ∃ (w_5_0 : mxxMat2),
    let w_6_0 : mxxMat2 := MxxRuntime.matrixAdd w_0_0 w_5_0
    ∃ (w_9_0 : mxxMat2),
      let w_10_0 : mxxMat2 := MxxRuntime.matrixAdd w_7_0 w_9_0
      scope_1661.constraints_0 w_1_0 w_8_0 w_4_0 w_5_0 w_6_0 w_9_0 w_10_0 outputs

abbrev scope_934.constraints_3 (w_0_0 : mxxMat2) (w_18_0 : mxxMat4) (w_19_0 : mxxMat4) (w_21_0 : mxxMat3) (w_22_0 : mxxMat2) (w_27_0 : mxxMat3) (w_28_0 : mxxMat2) (outputs : mxxMat2 × mxxMat2 × Unit) : Prop :=
  MxxRuntime.compactCenteredRebaseRuns 2048 w_18_0 w_19_0 ∧
  MxxRuntime.tensorRuns w_0_0 w_21_0 w_22_0 ∧
  MxxRuntime.tensorRuns w_0_0 w_27_0 w_28_0 ∧
  outputs = (w_22_0, (w_28_0, ()))

abbrev scope_934.constraints_2 (backend : MxxRuntime.BackendContext) (i_4 : Nat) (w_13_0 : mxxMat1) (w_15_0 : mxxMat1) (w_2_0 : Int) (w_5_0 : mxxMat3) (w_6_0 : mxxMat1) (w_7_0 : mxxMat3) (w_8_0 : mxxMat3) (w_9_0 : mxxMat4) (w_10_0 : mxxMat4) (w_14_0 : mxxMat3) (w_16_0 : mxxMat3) (w_17_0 : mxxMat3) (w_18_0 : mxxMat4) : Prop :=
  (Int.fmod ((Int.ofNat i_4)) (25)) < (1 + (Int.fmod ((Int.ofNat i_4)) (25))) ∧
  (1 + (Int.fmod ((Int.ofNat i_4)) (25))) ≤ 25 ∧
  MxxRuntime.sliceMatrix w_6_0 0 1 (Int.fmod ((Int.ofNat i_4)) (25)) (1 + (Int.fmod ((Int.ofNat i_4)) (25))) w_7_0 ∧
  0 ≤ w_2_0 ∧
  w_2_0 < 2 ∧
  2 = 2 ∧
  MxxRuntime.select w_2_0 [w_5_0, w_7_0] w_8_0 ∧
  MxxRuntime.gadgetDecomposeRuns backend 4096 25 w_8_0 w_9_0 ∧
  MxxRuntime.compactCenteredRebaseRuns 2048 w_9_0 w_10_0 ∧
  0 ≤ 0 ∧
  0 < 1 ∧
  1 ≤ 1 ∧
  (25) ≠ 0 ∧
  (25) ≠ 0 ∧
  0 ≤ (Int.fmod ((Int.ofNat i_4)) (25)) ∧
  (Int.fmod ((Int.ofNat i_4)) (25)) < (1 + (Int.fmod ((Int.ofNat i_4)) (25))) ∧
  (1 + (Int.fmod ((Int.ofNat i_4)) (25))) ≤ 25 ∧
  MxxRuntime.sliceMatrix w_13_0 0 1 (Int.fmod ((Int.ofNat i_4)) (25)) (1 + (Int.fmod ((Int.ofNat i_4)) (25))) w_14_0 ∧
  0 ≤ 0 ∧
  0 < 1 ∧
  1 ≤ 1 ∧
  (25) ≠ 0 ∧
  (25) ≠ 0 ∧
  0 ≤ (Int.fmod ((Int.ofNat i_4)) (25)) ∧
  (Int.fmod ((Int.ofNat i_4)) (25)) < (1 + (Int.fmod ((Int.ofNat i_4)) (25))) ∧
  (1 + (Int.fmod ((Int.ofNat i_4)) (25))) ≤ 25 ∧
  MxxRuntime.sliceMatrix w_15_0 0 1 (Int.fmod ((Int.ofNat i_4)) (25)) (1 + (Int.fmod ((Int.ofNat i_4)) (25))) w_16_0 ∧
  0 ≤ w_2_0 ∧
  w_2_0 < 2 ∧
  2 = 2 ∧
  MxxRuntime.select w_2_0 [w_14_0, w_16_0] w_17_0 ∧
  MxxRuntime.gadgetDecomposeRuns backend 4096 25 w_17_0 w_18_0

abbrev scope_934.constraints_1 (hashModel : MxxRuntime.HashModel) (i_0 : Nat) (i_1 : Nat) (i_2 : Nat) (i_3 : Nat) (i_4 : Nat) (w_3_0 : ByteArray) (w_4_0 : mxxMat1) (w_5_0 : mxxMat3) (w_6_0 : mxxMat1) : Prop :=
  (Int.fmod ((Int.ofNat i_4)) (25)) < (1 + (Int.fmod ((Int.ofNat i_4)) (25))) ∧
  (1 + (Int.fmod ((Int.ofNat i_4)) (25))) ≤ 25 ∧
  MxxRuntime.sliceMatrix w_4_0 0 1 (Int.fmod ((Int.ofNat i_4)) (25)) (1 + (Int.fmod ((Int.ofNat i_4)) (25))) w_5_0 ∧
  (5500) ≠ 0 ∧
  (5500) ≠ 0 ∧
  (5) ≠ 0 ∧
  (25) ≠ 0 ∧
  (5500) ≠ 0 ∧
  (5) ≠ 0 ∧
  (5500) ≠ 0 ∧
  (5) ≠ 0 ∧
  (25) ≠ 0 ∧
  (44000) ≠ 0 ∧
  (5500) ≠ 0 ∧
  (5500) ≠ 0 ∧
  (5) ≠ 0 ∧
  (25) ≠ 0 ∧
  (5500) ≠ 0 ∧
  (5) ≠ 0 ∧
  (5500) ≠ 0 ∧
  (5) ≠ 0 ∧
  (25) ≠ 0 ∧
  (44000) ≠ 0 ∧
  (2) ≠ 0 ∧
  (2) ≠ 0 ∧
  MxxRuntime.hashSample (hashModel) ([114, 110, 115, 45, 98, 103, 103, 47, 114, 104, 115, 47, 82, 104, 115, 73, 100, 40, 53, 41, 47, 48, 47, 49]) ([.bytes [112, 97, 114, 97, 109, 101, 116, 101, 114, 115], .decimal (mxxNat4), .bytes [112, 114, 111, 103, 114, 97, 109], .decimal (mxxNat6), .bytes [109, 101, 109, 98, 101, 114], .integer ((((1 + (Int.ofNat i_3)) + (2 * (Int.fdiv ((((((1 + (Int.ofNat i_2)) + (5000 * (Int.fdiv (44000) (5500)))) + ((125 * (Int.fdiv (44000) (5500))) * (Int.fdiv ((Int.fdiv ((Int.ofNat i_1)) (5))) (25)))) + ((25 * (Int.fdiv (44000) (5500))) * (Int.fmod ((Int.ofNat i_1)) (5)))) + ((Int.fdiv (44000) (5500)) * (Int.fmod ((Int.fdiv ((Int.ofNat i_1)) (5))) (25))))) (44000)))) + (2 * (Int.fmod ((((((1 + (Int.ofNat i_2)) + (5000 * (Int.fdiv (44000) (5500)))) + ((125 * (Int.fdiv (44000) (5500))) * (Int.fdiv ((Int.fdiv ((Int.ofNat i_1)) (5))) (25)))) + ((25 * (Int.fdiv (44000) (5500))) * (Int.fmod ((Int.ofNat i_1)) (5)))) + ((Int.fdiv (44000) (5500)) * (Int.fmod ((Int.fdiv ((Int.ofNat i_1)) (5))) (25))))) (44000))))), .bytes [100, 111, 109, 97, 105, 110], .u64Le ((Int.fdiv ((Int.ofNat i_0)) (2))), .u64Le ((Int.fmod ((Int.ofNat i_0)) (2))), .bytes [99, 111, 109, 112, 111, 110, 101, 110, 116], .u64Le (1)]) (w_3_0) w_6_0 ∧
  0 ≤ 0 ∧
  0 < 1 ∧
  1 ≤ 1 ∧
  (25) ≠ 0 ∧
  (25) ≠ 0 ∧
  0 ≤ (Int.fmod ((Int.ofNat i_4)) (25))

abbrev scope_934.constraints_0 (hashModel : MxxRuntime.HashModel) (i_0 : Nat) (i_1 : Nat) (i_2 : Nat) (i_3 : Nat) (i_4 : Nat) (w_3_0 : ByteArray) (w_4_0 : mxxMat1) : Prop :=
  0 ≤ ((Int.ofNat i_4)) ∧
  ((Int.ofNat i_4)) < 50 ∧
  (25) ≠ 0 ∧
  (5500) ≠ 0 ∧
  (5500) ≠ 0 ∧
  (5) ≠ 0 ∧
  (25) ≠ 0 ∧
  (5500) ≠ 0 ∧
  (5) ≠ 0 ∧
  (5500) ≠ 0 ∧
  (5) ≠ 0 ∧
  (25) ≠ 0 ∧
  (44000) ≠ 0 ∧
  (5500) ≠ 0 ∧
  (5500) ≠ 0 ∧
  (5) ≠ 0 ∧
  (25) ≠ 0 ∧
  (5500) ≠ 0 ∧
  (5) ≠ 0 ∧
  (5500) ≠ 0 ∧
  (5) ≠ 0 ∧
  (25) ≠ 0 ∧
  (44000) ≠ 0 ∧
  (2) ≠ 0 ∧
  (2) ≠ 0 ∧
  MxxRuntime.hashSample (hashModel) ([114, 110, 115, 45, 98, 103, 103, 47, 114, 104, 115, 47, 82, 104, 115, 73, 100, 40, 53, 41, 47, 48, 47, 49]) ([.bytes [112, 97, 114, 97, 109, 101, 116, 101, 114, 115], .decimal (mxxNat4), .bytes [112, 114, 111, 103, 114, 97, 109], .decimal (mxxNat6), .bytes [109, 101, 109, 98, 101, 114], .integer ((((1 + (Int.ofNat i_3)) + (2 * (Int.fdiv ((((((1 + (Int.ofNat i_2)) + (5000 * (Int.fdiv (44000) (5500)))) + ((125 * (Int.fdiv (44000) (5500))) * (Int.fdiv ((Int.fdiv ((Int.ofNat i_1)) (5))) (25)))) + ((25 * (Int.fdiv (44000) (5500))) * (Int.fmod ((Int.ofNat i_1)) (5)))) + ((Int.fdiv (44000) (5500)) * (Int.fmod ((Int.fdiv ((Int.ofNat i_1)) (5))) (25))))) (44000)))) + (2 * (Int.fmod ((((((1 + (Int.ofNat i_2)) + (5000 * (Int.fdiv (44000) (5500)))) + ((125 * (Int.fdiv (44000) (5500))) * (Int.fdiv ((Int.fdiv ((Int.ofNat i_1)) (5))) (25)))) + ((25 * (Int.fdiv (44000) (5500))) * (Int.fmod ((Int.ofNat i_1)) (5)))) + ((Int.fdiv (44000) (5500)) * (Int.fmod ((Int.fdiv ((Int.ofNat i_1)) (5))) (25))))) (44000))))), .bytes [100, 111, 109, 97, 105, 110], .u64Le ((Int.fdiv ((Int.ofNat i_0)) (2))), .u64Le ((Int.fmod ((Int.ofNat i_0)) (2))), .bytes [99, 111, 109, 112, 111, 110, 101, 110, 116], .u64Le (0)]) (w_3_0) w_4_0 ∧
  0 ≤ 0 ∧
  0 < 1 ∧
  1 ≤ 1 ∧
  (25) ≠ 0 ∧
  (25) ≠ 0 ∧
  0 ≤ (Int.fmod ((Int.ofNat i_4)) (25))

def scope_934 (backend : MxxRuntime.BackendContext) (hashModel : MxxRuntime.HashModel) (params : Params) (i_0 : Nat) (i_1 : Nat) (i_2 : Nat) (i_3 : Nat) (i_4 : Nat) (inputs : mxxMat1 × ByteArray × mxxMat1 × mxxMat1 × mxxMat1 × mxxMat1 × mxxMat1 × Unit) (outputs : mxxMat2 × mxxMat2 × Unit) : Prop :=
  let _params := params
  let _backend := backend
  let w_1_0 : mxxMat1 := inputs.1
  let w_3_0 : ByteArray := inputs.2.1
  let w_12_0 : mxxMat1 := inputs.2.2.1
  let w_13_0 : mxxMat1 := inputs.2.2.2.1
  let w_15_0 : mxxMat1 := inputs.2.2.2.2.1
  let w_23_0 : mxxMat1 := inputs.2.2.2.2.2.1
  let w_25_0 : mxxMat1 := inputs.2.2.2.2.2.2.1
  let w_0_0 : mxxMat2 := (MxxRuntime.unitRow ((Int.ofNat i_4)) : mxxMat2)
  let w_2_0 : Int := (Int.fdiv ((Int.ofNat i_4)) (25))
  ∃ (w_4_0 : mxxMat1),
    ∃ (w_5_0 : mxxMat3),
      ∃ (w_6_0 : mxxMat1),
        ∃ (w_7_0 : mxxMat3),
          ∃ (w_8_0 : mxxMat3),
            ∃ (w_9_0 : mxxMat4),
              ∃ (w_10_0 : mxxMat4),
                let w_11_0 : mxxMat3 := MxxRuntime.matrixMul w_1_0 w_10_0
                ∃ (w_14_0 : mxxMat3),
                  ∃ (w_16_0 : mxxMat3),
                    ∃ (w_17_0 : mxxMat3),
                      ∃ (w_18_0 : mxxMat4),
                        ∃ (w_19_0 : mxxMat4),
                          let w_20_0 : mxxMat3 := MxxRuntime.matrixMul w_12_0 w_19_0
                          let w_21_0 : mxxMat3 := MxxRuntime.matrixAdd w_11_0 w_20_0
                          ∃ (w_22_0 : mxxMat2),
                            let w_24_0 : mxxMat3 := MxxRuntime.matrixMul w_23_0 w_10_0
                            let w_26_0 : mxxMat3 := MxxRuntime.matrixMul w_25_0 w_19_0
                            let w_27_0 : mxxMat3 := MxxRuntime.matrixAdd w_24_0 w_26_0
                            ∃ (w_28_0 : mxxMat2),
                              scope_934.constraints_0 hashModel i_0 i_1 i_2 i_3 i_4 w_3_0 w_4_0 ∧
    scope_934.constraints_1 hashModel i_0 i_1 i_2 i_3 i_4 w_3_0 w_4_0 w_5_0 w_6_0 ∧
    scope_934.constraints_2 backend i_4 w_13_0 w_15_0 w_2_0 w_5_0 w_6_0 w_7_0 w_8_0 w_9_0 w_10_0 w_14_0 w_16_0 w_17_0 w_18_0 ∧
    scope_934.constraints_3 w_0_0 w_18_0 w_19_0 w_21_0 w_22_0 w_27_0 w_28_0 outputs

abbrev scope_1662.constraints_0 (w_1_0 : Fin 50 → mxxMat2) (w_8_0 : Fin 50 → mxxMat2) (w_4_0 : Int) (w_5_0 : mxxMat2) (w_6_0 : mxxMat2) (w_9_0 : mxxMat2) (w_10_0 : mxxMat2) (outputs : mxxMat2 × mxxMat2 × Unit) : Prop :=
  0 ≤ w_4_0 ∧
  w_4_0 < 50 ∧
  MxxRuntime.familyGetDynamic w_1_0 w_4_0 w_5_0 ∧
  0 ≤ w_4_0 ∧
  w_4_0 < 50 ∧
  MxxRuntime.familyGetDynamic w_8_0 w_4_0 w_9_0 ∧
  outputs = (w_6_0, (w_10_0, ()))

def scope_1662 (backend : MxxRuntime.BackendContext) (_ : MxxRuntime.HashModel) (params : Params) (_ : Nat) (_ : Nat) (_ : Nat) (_ : Nat) (i_4 : Nat) (inputs : mxxMat2 × mxxMat2 × (Fin 50 → mxxMat2) × (Fin 50 → mxxMat2) × Unit) (outputs : mxxMat2 × mxxMat2 × Unit) : Prop :=
  let _params := params
  let _backend := backend
  let w_0_0 : mxxMat2 := inputs.1
  let w_7_0 : mxxMat2 := inputs.2.1
  let w_1_0 : Fin 50 → mxxMat2 := inputs.2.2.1
  let w_8_0 : Fin 50 → mxxMat2 := inputs.2.2.2.1
  let w_2_0 : Int := (Int.ofNat i_4)
  let w_3_0 : Int := 2
  let w_4_0 : Int := (w_2_0 + w_3_0)
  ∃ (w_5_0 : mxxMat2),
    let w_6_0 : mxxMat2 := MxxRuntime.matrixAdd w_0_0 w_5_0
    ∃ (w_9_0 : mxxMat2),
      let w_10_0 : mxxMat2 := MxxRuntime.matrixAdd w_7_0 w_9_0
      scope_1662.constraints_0 w_1_0 w_8_0 w_4_0 w_5_0 w_6_0 w_9_0 w_10_0 outputs

set_option genInjectivity false in
set_option genSizeOf false in
structure scope_1550.Witness where
  w_6_0 : Int
  w_7_0 : Fin 50 → mxxMat2
  w_7_1 : Fin 50 → mxxMat2
  w_8_0 : mxxMat2
  w_9_0 : mxxMat2
  w_11_0 : mxxMat2
  w_12_0 : mxxMat2
  w_14_0 : mxxMat2
  w_14_1 : mxxMat2
  w_15_0 : mxxMat1
  w_17_0 : mxxMat1
  w_20_0 : mxxMat1
  w_22_0 : mxxMat1
  w_23_0 : mxxMat1
  w_24_0 : mxxMat1
  w_25_0 : Fin 50 → mxxMat2
  w_25_1 : Fin 50 → mxxMat2
  w_26_0 : mxxMat2
  w_27_0 : mxxMat2
  w_29_0 : mxxMat2
  w_30_0 : mxxMat2
  w_32_0 : mxxMat2
  w_32_1 : mxxMat2
  w_33_0 : mxxMat1
  w_36_0 : mxxMat1
  w_39_0 : mxxMat1
  w_42_0 : mxxMat1

abbrev scope_1550.constraints_3 (w_32_0 : mxxMat2) (w_32_1 : mxxMat2) (w_33_0 : mxxMat1) (w_34_0 : mxxMat1) (w_36_0 : mxxMat1) (w_37_0 : mxxMat1) (w_39_0 : mxxMat1) (w_40_0 : mxxMat1) (w_42_0 : mxxMat1) (w_43_0 : mxxMat1) (outputs : mxxMat1 × mxxMat1 × mxxMat1 × mxxMat1 × Unit) : Prop :=
  0 ≤ 0 ∧
  0 < 25 ∧
  25 ≤ 50 ∧
  MxxRuntime.sliceMatrix w_32_0 0 1 0 25 w_33_0 ∧
  0 ≤ 0 ∧
  0 < 1 ∧
  1 ≤ 1 ∧
  0 ≤ 25 ∧
  25 < 50 ∧
  50 ≤ 50 ∧
  MxxRuntime.sliceMatrix w_32_0 0 1 25 50 w_36_0 ∧
  0 ≤ 0 ∧
  0 < 1 ∧
  1 ≤ 1 ∧
  0 ≤ 0 ∧
  0 < 25 ∧
  25 ≤ 50 ∧
  MxxRuntime.sliceMatrix w_32_1 0 1 0 25 w_39_0 ∧
  0 ≤ 0 ∧
  0 < 1 ∧
  1 ≤ 1 ∧
  0 ≤ 25 ∧
  25 < 50 ∧
  50 ≤ 50 ∧
  MxxRuntime.sliceMatrix w_32_1 0 1 25 50 w_42_0 ∧
  outputs = (w_34_0, (w_37_0, (w_40_0, (w_43_0, ()))))

abbrev scope_1550.constraints_2 (backend : MxxRuntime.BackendContext) (hashModel : MxxRuntime.HashModel) (params : Params) (i_0 : Nat) (i_1 : Nat) (i_2 : Nat) (i_3 : Nat) (w_16_0 : ByteArray) (w_18_0 : Fin 88000 → mxxMat1) (w_21_0 : Fin 88000 → mxxMat1) (w_14_1 : mxxMat2) (w_15_0 : mxxMat1) (w_17_0 : mxxMat1) (w_19_0 : Int) (w_20_0 : mxxMat1) (w_22_0 : mxxMat1) (w_23_0 : mxxMat1) (w_24_0 : mxxMat1) (w_25_0 : Fin 50 → mxxMat2) (w_25_1 : Fin 50 → mxxMat2) (w_26_0 : mxxMat2) (w_27_0 : mxxMat2) (w_28_0 : mxxMat2) (w_29_0 : mxxMat2) (w_30_0 : mxxMat2) (w_31_0 : mxxMat2) (w_32_0 : mxxMat2) (w_32_1 : mxxMat2) : Prop :=
  (44000) ≠ 0 ∧
  0 ≤ w_19_0 ∧
  w_19_0 < 88000 ∧
  MxxRuntime.familyGetDynamic w_18_0 w_19_0 w_20_0 ∧
  0 ≤ w_19_0 ∧
  w_19_0 < 88000 ∧
  MxxRuntime.familyGetDynamic w_21_0 w_19_0 w_22_0 ∧
  0 ≤ 0 ∧
  0 < 1 ∧
  1 ≤ 1 ∧
  0 ≤ 0 ∧
  0 < 25 ∧
  25 ≤ 50 ∧
  MxxRuntime.sliceMatrix w_14_1 0 1 0 25 w_23_0 ∧
  0 ≤ 0 ∧
  0 < 1 ∧
  1 ≤ 1 ∧
  0 ≤ 25 ∧
  25 < 50 ∧
  50 ≤ 50 ∧
  MxxRuntime.sliceMatrix w_14_1 0 1 25 50 w_24_0 ∧
  (50) = 50 ∧
  (∀ i : Fin 50, scope_934 backend hashModel params i_0 i_1 i_2 i_3 i (w_15_0, (w_16_0, (w_17_0, (w_20_0, (w_22_0, (w_23_0, (w_24_0, ()))))))) ((w_25_0 i), ((w_25_1 i), ()))) ∧
  MxxRuntime.familyGetStatic w_25_0 (0) w_26_0 ∧
  MxxRuntime.familyGetStatic w_25_0 (1) w_27_0 ∧
  MxxRuntime.familyGetStatic w_25_1 (0) w_29_0 ∧
  MxxRuntime.familyGetStatic w_25_1 (1) w_30_0 ∧
  0 ≤ (48) ∧
  MxxIR.IterRuns (fun (i : Nat) (current next : mxxMat2 × mxxMat2 × Unit) => scope_1662 backend hashModel params i_0 i_1 i_2 i_3 i (current.1, (current.2.1, (w_25_0, (w_25_1, ())))) next) (Int.toNat (48)) (w_28_0, (w_31_0, ())) (w_32_0, (w_32_1, ())) ∧
  0 ≤ 0 ∧
  0 < 1 ∧
  1 ≤ 1

abbrev scope_1550.constraints_1 (w_14_0 : mxxMat2) (w_15_0 : mxxMat1) (w_17_0 : mxxMat1) : Prop :=
  0 < 1 ∧
  1 ≤ 1 ∧
  0 ≤ 0 ∧
  0 < 25 ∧
  25 ≤ 50 ∧
  MxxRuntime.sliceMatrix w_14_0 0 1 0 25 w_15_0 ∧
  0 ≤ 0 ∧
  0 < 1 ∧
  1 ≤ 1 ∧
  0 ≤ 25 ∧
  25 < 50 ∧
  50 ≤ 50 ∧
  MxxRuntime.sliceMatrix w_14_0 0 1 25 50 w_17_0 ∧
  (5500) ≠ 0 ∧
  (5500) ≠ 0 ∧
  (5) ≠ 0 ∧
  (25) ≠ 0 ∧
  (5500) ≠ 0 ∧
  (5) ≠ 0 ∧
  (5500) ≠ 0 ∧
  (5) ≠ 0 ∧
  (25) ≠ 0 ∧
  (44000) ≠ 0 ∧
  (5500) ≠ 0 ∧
  (5500) ≠ 0 ∧
  (5) ≠ 0 ∧
  (25) ≠ 0 ∧
  (5500) ≠ 0 ∧
  (5) ≠ 0 ∧
  (5500) ≠ 0 ∧
  (5) ≠ 0 ∧
  (25) ≠ 0

abbrev scope_1550.constraints_0 (backend : MxxRuntime.BackendContext) (hashModel : MxxRuntime.HashModel) (params : Params) (i_0 : Nat) (i_1 : Nat) (i_2 : Nat) (i_3 : Nat) (w_1_0 : ByteArray) (w_2_0 : Fin 176000 → Int) (w_5_0 : Int) (w_6_0 : Int) (w_7_0 : Fin 50 → mxxMat2) (w_7_1 : Fin 50 → mxxMat2) (w_8_0 : mxxMat2) (w_9_0 : mxxMat2) (w_10_0 : mxxMat2) (w_11_0 : mxxMat2) (w_12_0 : mxxMat2) (w_13_0 : mxxMat2) (w_14_0 : mxxMat2) (w_14_1 : mxxMat2) : Prop :=
  (5500) ≠ 0 ∧
  (5500) ≠ 0 ∧
  (5) ≠ 0 ∧
  (25) ≠ 0 ∧
  (5500) ≠ 0 ∧
  (5) ≠ 0 ∧
  (5500) ≠ 0 ∧
  (5) ≠ 0 ∧
  (25) ≠ 0 ∧
  (44000) ≠ 0 ∧
  (5500) ≠ 0 ∧
  (5500) ≠ 0 ∧
  (5) ≠ 0 ∧
  (25) ≠ 0 ∧
  (5500) ≠ 0 ∧
  (5) ≠ 0 ∧
  (5500) ≠ 0 ∧
  (5) ≠ 0 ∧
  (25) ≠ 0 ∧
  (44000) ≠ 0 ∧
  0 ≤ w_5_0 ∧
  w_5_0 < 176000 ∧
  MxxRuntime.familyGetDynamic w_2_0 w_5_0 w_6_0 ∧
  (50) = 50 ∧
  (∀ i : Fin 50, scope_933 backend hashModel params i_0 i_1 i_2 i_3 i (w_1_0, (w_6_0, ())) ((w_7_0 i), ((w_7_1 i), ()))) ∧
  MxxRuntime.familyGetStatic w_7_0 (0) w_8_0 ∧
  MxxRuntime.familyGetStatic w_7_0 (1) w_9_0 ∧
  MxxRuntime.familyGetStatic w_7_1 (0) w_11_0 ∧
  MxxRuntime.familyGetStatic w_7_1 (1) w_12_0 ∧
  0 ≤ (48) ∧
  MxxIR.IterRuns (fun (i : Nat) (current next : mxxMat2 × mxxMat2 × Unit) => scope_1661 backend hashModel params i_0 i_1 i_2 i_3 i (current.1, (current.2.1, (w_7_0, (w_7_1, ())))) next) (Int.toNat (48)) (w_10_0, (w_13_0, ())) (w_14_0, (w_14_1, ())) ∧
  0 ≤ 0

abbrev scope_1550.body (backend : MxxRuntime.BackendContext) (hashModel : MxxRuntime.HashModel) (params : Params) (i_0 : Nat) (i_1 : Nat) (i_2 : Nat) (i_3 : Nat) (inputs : mxxMat1 × mxxMat1 × mxxMat1 × mxxMat1 × ByteArray × (Fin 176000 → Int) × Int × ByteArray × (Fin 88000 → mxxMat1) × (Fin 88000 → mxxMat1) × Unit) (outputs : mxxMat1 × mxxMat1 × mxxMat1 × mxxMat1 × Unit) (witness : scope_1550.Witness) : Prop :=
  let _params := params
  let _backend := backend
  let w_0_0 : mxxMat1 := inputs.1
  let w_35_0 : mxxMat1 := inputs.2.1
  let w_38_0 : mxxMat1 := inputs.2.2.1
  let w_41_0 : mxxMat1 := inputs.2.2.2.1
  let w_1_0 : ByteArray := inputs.2.2.2.2.1
  let w_2_0 : Fin 176000 → Int := inputs.2.2.2.2.2.1
  let w_3_0 : Int := inputs.2.2.2.2.2.2.1
  let w_16_0 : ByteArray := inputs.2.2.2.2.2.2.2.1
  let w_18_0 : Fin 88000 → mxxMat1 := inputs.2.2.2.2.2.2.2.2.1
  let w_21_0 : Fin 88000 → mxxMat1 := inputs.2.2.2.2.2.2.2.2.2.1
  let w_4_0 : Int := (((1 + (Int.ofNat i_3)) + (2 * (Int.fdiv ((((((1 + (Int.ofNat i_2)) + (5000 * (Int.fdiv (44000) (5500)))) + ((125 * (Int.fdiv (44000) (5500))) * (Int.fdiv ((Int.fdiv ((Int.ofNat i_1)) (5))) (25)))) + ((25 * (Int.fdiv (44000) (5500))) * (Int.fmod ((Int.ofNat i_1)) (5)))) + ((Int.fdiv (44000) (5500)) * (Int.fmod ((Int.fdiv ((Int.ofNat i_1)) (5))) (25))))) (44000)))) + (2 * (Int.fmod ((((((1 + (Int.ofNat i_2)) + (5000 * (Int.fdiv (44000) (5500)))) + ((125 * (Int.fdiv (44000) (5500))) * (Int.fdiv ((Int.fdiv ((Int.ofNat i_1)) (5))) (25)))) + ((25 * (Int.fdiv (44000) (5500))) * (Int.fmod ((Int.ofNat i_1)) (5)))) + ((Int.fdiv (44000) (5500)) * (Int.fmod ((Int.fdiv ((Int.ofNat i_1)) (5))) (25))))) (44000))))
  let w_5_0 : Int := (w_3_0 + w_4_0)
  let w_6_0 := witness.w_6_0
  let w_7_0 := witness.w_7_0
  let w_7_1 := witness.w_7_1
  let w_8_0 := witness.w_8_0
  let w_9_0 := witness.w_9_0
  let w_10_0 : mxxMat2 := MxxRuntime.matrixAdd w_8_0 w_9_0
  let w_11_0 := witness.w_11_0
  let w_12_0 := witness.w_12_0
  let w_13_0 : mxxMat2 := MxxRuntime.matrixAdd w_11_0 w_12_0
  let w_14_0 := witness.w_14_0
  let w_14_1 := witness.w_14_1
  let w_15_0 := witness.w_15_0
  let w_17_0 := witness.w_17_0
  let w_19_0 : Int := (((1 + (Int.ofNat i_3)) + (2 * (Int.fdiv ((((((1 + (Int.ofNat i_2)) + (5000 * (Int.fdiv (44000) (5500)))) + ((125 * (Int.fdiv (44000) (5500))) * (Int.fdiv ((Int.fdiv ((Int.ofNat i_1)) (5))) (25)))) + ((25 * (Int.fdiv (44000) (5500))) * (Int.fmod ((Int.ofNat i_1)) (5)))) + ((Int.fdiv (44000) (5500)) * (Int.fmod ((Int.fdiv ((Int.ofNat i_1)) (5))) (25))))) (44000)))) + (2 * (Int.fmod ((((((1 + (Int.ofNat i_2)) + (5000 * (Int.fdiv (44000) (5500)))) + ((125 * (Int.fdiv (44000) (5500))) * (Int.fdiv ((Int.fdiv ((Int.ofNat i_1)) (5))) (25)))) + ((25 * (Int.fdiv (44000) (5500))) * (Int.fmod ((Int.ofNat i_1)) (5)))) + ((Int.fdiv (44000) (5500)) * (Int.fmod ((Int.fdiv ((Int.ofNat i_1)) (5))) (25))))) (44000))))
  let w_20_0 := witness.w_20_0
  let w_22_0 := witness.w_22_0
  let w_23_0 := witness.w_23_0
  let w_24_0 := witness.w_24_0
  let w_25_0 := witness.w_25_0
  let w_25_1 := witness.w_25_1
  let w_26_0 := witness.w_26_0
  let w_27_0 := witness.w_27_0
  let w_28_0 : mxxMat2 := MxxRuntime.matrixAdd w_26_0 w_27_0
  let w_29_0 := witness.w_29_0
  let w_30_0 := witness.w_30_0
  let w_31_0 : mxxMat2 := MxxRuntime.matrixAdd w_29_0 w_30_0
  let w_32_0 := witness.w_32_0
  let w_32_1 := witness.w_32_1
  let w_33_0 := witness.w_33_0
  let w_34_0 : mxxMat1 := MxxRuntime.matrixAdd w_0_0 w_33_0
  let w_36_0 := witness.w_36_0
  let w_37_0 : mxxMat1 := MxxRuntime.matrixAdd w_35_0 w_36_0
  let w_39_0 := witness.w_39_0
  let w_40_0 : mxxMat1 := MxxRuntime.matrixAdd w_38_0 w_39_0
  let w_42_0 := witness.w_42_0
  let w_43_0 : mxxMat1 := MxxRuntime.matrixAdd w_41_0 w_42_0
  scope_1550.constraints_0 backend hashModel params i_0 i_1 i_2 i_3 w_1_0 w_2_0 w_5_0 w_6_0 w_7_0 w_7_1 w_8_0 w_9_0 w_10_0 w_11_0 w_12_0 w_13_0 w_14_0 w_14_1 ∧
    scope_1550.constraints_1 w_14_0 w_15_0 w_17_0 ∧
    scope_1550.constraints_2 backend hashModel params i_0 i_1 i_2 i_3 w_16_0 w_18_0 w_21_0 w_14_1 w_15_0 w_17_0 w_19_0 w_20_0 w_22_0 w_23_0 w_24_0 w_25_0 w_25_1 w_26_0 w_27_0 w_28_0 w_29_0 w_30_0 w_31_0 w_32_0 w_32_1 ∧
    scope_1550.constraints_3 w_32_0 w_32_1 w_33_0 w_34_0 w_36_0 w_37_0 w_39_0 w_40_0 w_42_0 w_43_0 outputs

def scope_1550 (backend : MxxRuntime.BackendContext) (hashModel : MxxRuntime.HashModel) (params : Params) (i_0 : Nat) (i_1 : Nat) (i_2 : Nat) (i_3 : Nat) (inputs : mxxMat1 × mxxMat1 × mxxMat1 × mxxMat1 × ByteArray × (Fin 176000 → Int) × Int × ByteArray × (Fin 88000 → mxxMat1) × (Fin 88000 → mxxMat1) × Unit) (outputs : mxxMat1 × mxxMat1 × mxxMat1 × mxxMat1 × Unit) : Prop :=
  ∃ witness : scope_1550.Witness,
    scope_1550.body backend hashModel params i_0 i_1 i_2 i_3 inputs outputs witness

abbrev scope_825.constraints_1 (backend : MxxRuntime.BackendContext) (hashModel : MxxRuntime.HashModel) (i_0 : Nat) (i_3 : Nat) (w_1_0 : ByteArray) (w_2_0 : Int) (w_14_0 : mxxMat1) (w_16_0 : mxxMat1) (w_0_0 : mxxMat2) (w_4_0 : Int) (w_15_0 : mxxMat3) (w_17_0 : mxxMat3) (w_18_0 : mxxMat3) (w_19_0 : mxxMat4) (w_20_0 : mxxMat4) (w_22_0 : mxxMat3) (w_23_0 : mxxMat2) (w_24_0 : mxxMat1) (w_26_0 : mxxMat1) (w_28_0 : mxxMat3) (w_29_0 : mxxMat2) (outputs : mxxMat2 × mxxMat2 × Unit) : Prop :=
  0 < 1 ∧
  1 ≤ 1 ∧
  (25) ≠ 0 ∧
  (25) ≠ 0 ∧
  0 ≤ (Int.fmod ((Int.ofNat i_3)) (25)) ∧
  (Int.fmod ((Int.ofNat i_3)) (25)) < (1 + (Int.fmod ((Int.ofNat i_3)) (25))) ∧
  (1 + (Int.fmod ((Int.ofNat i_3)) (25))) ≤ 25 ∧
  MxxRuntime.sliceMatrix w_14_0 0 1 (Int.fmod ((Int.ofNat i_3)) (25)) (1 + (Int.fmod ((Int.ofNat i_3)) (25))) w_15_0 ∧
  0 ≤ 0 ∧
  0 < 1 ∧
  1 ≤ 1 ∧
  (25) ≠ 0 ∧
  (25) ≠ 0 ∧
  0 ≤ (Int.fmod ((Int.ofNat i_3)) (25)) ∧
  (Int.fmod ((Int.ofNat i_3)) (25)) < (1 + (Int.fmod ((Int.ofNat i_3)) (25))) ∧
  (1 + (Int.fmod ((Int.ofNat i_3)) (25))) ≤ 25 ∧
  MxxRuntime.sliceMatrix w_16_0 0 1 (Int.fmod ((Int.ofNat i_3)) (25)) (1 + (Int.fmod ((Int.ofNat i_3)) (25))) w_17_0 ∧
  0 ≤ w_4_0 ∧
  w_4_0 < 2 ∧
  2 = 2 ∧
  MxxRuntime.select w_4_0 [w_15_0, w_17_0] w_18_0 ∧
  MxxRuntime.gadgetDecomposeRuns backend 4096 25 w_18_0 w_19_0 ∧
  MxxRuntime.compactCenteredRebaseRuns 2048 w_19_0 w_20_0 ∧
  MxxRuntime.tensorRuns w_0_0 w_22_0 w_23_0 ∧
  (2) ≠ 0 ∧
  MxxRuntime.hashSample (hashModel) ([114, 110, 115, 45, 98, 103, 103, 47, 114, 111, 111, 116, 45, 105, 110, 112, 117, 116, 47, 100, 105, 111, 50, 47, 108, 97, 98, 101, 108, 45, 48]) ([.bytes [109, 101, 109, 98, 101, 114], .integer w_2_0, .bytes [100, 111, 109, 97, 105, 110], .u64Le ((Int.fdiv ((Int.ofNat i_0)) (2))), .bytes [99, 111, 109, 112, 111, 110, 101, 110, 116], .u64Le (2)]) (w_1_0) w_24_0 ∧
  (2) ≠ 0 ∧
  MxxRuntime.hashSample (hashModel) ([114, 110, 115, 45, 98, 103, 103, 47, 114, 111, 111, 116, 45, 105, 110, 112, 117, 116, 47, 100, 105, 111, 50, 47, 108, 97, 98, 101, 108, 45, 48]) ([.bytes [109, 101, 109, 98, 101, 114], .integer w_2_0, .bytes [100, 111, 109, 97, 105, 110], .u64Le ((Int.fdiv ((Int.ofNat i_0)) (2))), .bytes [99, 111, 109, 112, 111, 110, 101, 110, 116], .u64Le (3)]) (w_1_0) w_26_0 ∧
  MxxRuntime.tensorRuns w_0_0 w_28_0 w_29_0 ∧
  outputs = (w_23_0, (w_29_0, ()))

abbrev scope_825.constraints_0 (backend : MxxRuntime.BackendContext) (hashModel : MxxRuntime.HashModel) (i_0 : Nat) (i_3 : Nat) (w_1_0 : ByteArray) (w_2_0 : Int) (w_5_0 : mxxMat1) (w_7_0 : mxxMat1) (w_3_0 : mxxMat1) (w_4_0 : Int) (w_6_0 : mxxMat3) (w_8_0 : mxxMat3) (w_9_0 : mxxMat3) (w_10_0 : mxxMat4) (w_11_0 : mxxMat4) (w_13_0 : mxxMat1) : Prop :=
  0 ≤ ((Int.ofNat i_3)) ∧
  ((Int.ofNat i_3)) < 50 ∧
  (2) ≠ 0 ∧
  MxxRuntime.hashSample (hashModel) ([114, 110, 115, 45, 98, 103, 103, 47, 114, 111, 111, 116, 45, 105, 110, 112, 117, 116, 47, 100, 105, 111, 50, 47, 108, 97, 98, 101, 108, 45, 48]) ([.bytes [109, 101, 109, 98, 101, 114], .integer w_2_0, .bytes [100, 111, 109, 97, 105, 110], .u64Le ((Int.fdiv ((Int.ofNat i_0)) (2))), .bytes [99, 111, 109, 112, 111, 110, 101, 110, 116], .u64Le (0)]) (w_1_0) w_3_0 ∧
  (25) ≠ 0 ∧
  0 ≤ 0 ∧
  0 < 1 ∧
  1 ≤ 1 ∧
  (25) ≠ 0 ∧
  (25) ≠ 0 ∧
  0 ≤ (Int.fmod ((Int.ofNat i_3)) (25)) ∧
  (Int.fmod ((Int.ofNat i_3)) (25)) < (1 + (Int.fmod ((Int.ofNat i_3)) (25))) ∧
  (1 + (Int.fmod ((Int.ofNat i_3)) (25))) ≤ 25 ∧
  MxxRuntime.sliceMatrix w_5_0 0 1 (Int.fmod ((Int.ofNat i_3)) (25)) (1 + (Int.fmod ((Int.ofNat i_3)) (25))) w_6_0 ∧
  0 ≤ 0 ∧
  0 < 1 ∧
  1 ≤ 1 ∧
  (25) ≠ 0 ∧
  (25) ≠ 0 ∧
  0 ≤ (Int.fmod ((Int.ofNat i_3)) (25)) ∧
  (Int.fmod ((Int.ofNat i_3)) (25)) < (1 + (Int.fmod ((Int.ofNat i_3)) (25))) ∧
  (1 + (Int.fmod ((Int.ofNat i_3)) (25))) ≤ 25 ∧
  MxxRuntime.sliceMatrix w_7_0 0 1 (Int.fmod ((Int.ofNat i_3)) (25)) (1 + (Int.fmod ((Int.ofNat i_3)) (25))) w_8_0 ∧
  0 ≤ w_4_0 ∧
  w_4_0 < 2 ∧
  2 = 2 ∧
  MxxRuntime.select w_4_0 [w_6_0, w_8_0] w_9_0 ∧
  MxxRuntime.gadgetDecomposeRuns backend 4096 25 w_9_0 w_10_0 ∧
  MxxRuntime.compactCenteredRebaseRuns 2048 w_10_0 w_11_0 ∧
  (2) ≠ 0 ∧
  MxxRuntime.hashSample (hashModel) ([114, 110, 115, 45, 98, 103, 103, 47, 114, 111, 111, 116, 45, 105, 110, 112, 117, 116, 47, 100, 105, 111, 50, 47, 108, 97, 98, 101, 108, 45, 48]) ([.bytes [109, 101, 109, 98, 101, 114], .integer w_2_0, .bytes [100, 111, 109, 97, 105, 110], .u64Le ((Int.fdiv ((Int.ofNat i_0)) (2))), .bytes [99, 111, 109, 112, 111, 110, 101, 110, 116], .u64Le (1)]) (w_1_0) w_13_0 ∧
  0 ≤ 0

def scope_825 (backend : MxxRuntime.BackendContext) (hashModel : MxxRuntime.HashModel) (params : Params) (i_0 : Nat) (_ : Nat) (_ : Nat) (i_3 : Nat) (inputs : ByteArray × Int × mxxMat1 × mxxMat1 × mxxMat1 × mxxMat1 × Unit) (outputs : mxxMat2 × mxxMat2 × Unit) : Prop :=
  let _params := params
  let _backend := backend
  let w_1_0 : ByteArray := inputs.1
  let w_2_0 : Int := inputs.2.1
  let w_5_0 : mxxMat1 := inputs.2.2.1
  let w_7_0 : mxxMat1 := inputs.2.2.2.1
  let w_14_0 : mxxMat1 := inputs.2.2.2.2.1
  let w_16_0 : mxxMat1 := inputs.2.2.2.2.2.1
  let w_0_0 : mxxMat2 := (MxxRuntime.unitRow ((Int.ofNat i_3)) : mxxMat2)
  ∃ (w_3_0 : mxxMat1),
    let w_4_0 : Int := (Int.fdiv ((Int.ofNat i_3)) (25))
    ∃ (w_6_0 : mxxMat3),
      ∃ (w_8_0 : mxxMat3),
        ∃ (w_9_0 : mxxMat3),
          ∃ (w_10_0 : mxxMat4),
            ∃ (w_11_0 : mxxMat4),
              let w_12_0 : mxxMat3 := MxxRuntime.matrixMul w_3_0 w_11_0
              ∃ (w_13_0 : mxxMat1),
                ∃ (w_15_0 : mxxMat3),
                  ∃ (w_17_0 : mxxMat3),
                    ∃ (w_18_0 : mxxMat3),
                      ∃ (w_19_0 : mxxMat4),
                        ∃ (w_20_0 : mxxMat4),
                          let w_21_0 : mxxMat3 := MxxRuntime.matrixMul w_13_0 w_20_0
                          let w_22_0 : mxxMat3 := MxxRuntime.matrixAdd w_12_0 w_21_0
                          ∃ (w_23_0 : mxxMat2),
                            ∃ (w_24_0 : mxxMat1),
                              let w_25_0 : mxxMat3 := MxxRuntime.matrixMul w_24_0 w_11_0
                              ∃ (w_26_0 : mxxMat1),
                                let w_27_0 : mxxMat3 := MxxRuntime.matrixMul w_26_0 w_20_0
                                let w_28_0 : mxxMat3 := MxxRuntime.matrixAdd w_25_0 w_27_0
                                ∃ (w_29_0 : mxxMat2),
                                  scope_825.constraints_0 backend hashModel i_0 i_3 w_1_0 w_2_0 w_5_0 w_7_0 w_3_0 w_4_0 w_6_0 w_8_0 w_9_0 w_10_0 w_11_0 w_13_0 ∧
    scope_825.constraints_1 backend hashModel i_0 i_3 w_1_0 w_2_0 w_14_0 w_16_0 w_0_0 w_4_0 w_15_0 w_17_0 w_18_0 w_19_0 w_20_0 w_22_0 w_23_0 w_24_0 w_26_0 w_28_0 w_29_0 outputs

abbrev scope_1551.constraints_0 (w_1_0 : Fin 50 → mxxMat2) (w_8_0 : Fin 50 → mxxMat2) (w_4_0 : Int) (w_5_0 : mxxMat2) (w_6_0 : mxxMat2) (w_9_0 : mxxMat2) (w_10_0 : mxxMat2) (outputs : mxxMat2 × mxxMat2 × Unit) : Prop :=
  0 ≤ w_4_0 ∧
  w_4_0 < 50 ∧
  MxxRuntime.familyGetDynamic w_1_0 w_4_0 w_5_0 ∧
  0 ≤ w_4_0 ∧
  w_4_0 < 50 ∧
  MxxRuntime.familyGetDynamic w_8_0 w_4_0 w_9_0 ∧
  outputs = (w_6_0, (w_10_0, ()))

def scope_1551 (backend : MxxRuntime.BackendContext) (_ : MxxRuntime.HashModel) (params : Params) (_ : Nat) (_ : Nat) (_ : Nat) (i_3 : Nat) (inputs : mxxMat2 × mxxMat2 × (Fin 50 → mxxMat2) × (Fin 50 → mxxMat2) × Unit) (outputs : mxxMat2 × mxxMat2 × Unit) : Prop :=
  let _params := params
  let _backend := backend
  let w_0_0 : mxxMat2 := inputs.1
  let w_7_0 : mxxMat2 := inputs.2.1
  let w_1_0 : Fin 50 → mxxMat2 := inputs.2.2.1
  let w_8_0 : Fin 50 → mxxMat2 := inputs.2.2.2.1
  let w_2_0 : Int := (Int.ofNat i_3)
  let w_3_0 : Int := 2
  let w_4_0 : Int := (w_2_0 + w_3_0)
  ∃ (w_5_0 : mxxMat2),
    let w_6_0 : mxxMat2 := MxxRuntime.matrixAdd w_0_0 w_5_0
    ∃ (w_9_0 : mxxMat2),
      let w_10_0 : mxxMat2 := MxxRuntime.matrixAdd w_7_0 w_9_0
      scope_1551.constraints_0 w_1_0 w_8_0 w_4_0 w_5_0 w_6_0 w_9_0 w_10_0 outputs

abbrev scope_826.constraints_3 (w_0_0 : mxxMat2) (w_18_0 : mxxMat4) (w_19_0 : mxxMat4) (w_21_0 : mxxMat3) (w_22_0 : mxxMat2) (w_27_0 : mxxMat3) (w_28_0 : mxxMat2) (outputs : mxxMat2 × mxxMat2 × Unit) : Prop :=
  MxxRuntime.compactCenteredRebaseRuns 2048 w_18_0 w_19_0 ∧
  MxxRuntime.tensorRuns w_0_0 w_21_0 w_22_0 ∧
  MxxRuntime.tensorRuns w_0_0 w_27_0 w_28_0 ∧
  outputs = (w_22_0, (w_28_0, ()))

abbrev scope_826.constraints_2 (backend : MxxRuntime.BackendContext) (i_3 : Nat) (w_13_0 : mxxMat1) (w_15_0 : mxxMat1) (w_2_0 : Int) (w_5_0 : mxxMat3) (w_6_0 : mxxMat1) (w_7_0 : mxxMat3) (w_8_0 : mxxMat3) (w_9_0 : mxxMat4) (w_10_0 : mxxMat4) (w_14_0 : mxxMat3) (w_16_0 : mxxMat3) (w_17_0 : mxxMat3) (w_18_0 : mxxMat4) : Prop :=
  (Int.fmod ((Int.ofNat i_3)) (25)) < (1 + (Int.fmod ((Int.ofNat i_3)) (25))) ∧
  (1 + (Int.fmod ((Int.ofNat i_3)) (25))) ≤ 25 ∧
  MxxRuntime.sliceMatrix w_6_0 0 1 (Int.fmod ((Int.ofNat i_3)) (25)) (1 + (Int.fmod ((Int.ofNat i_3)) (25))) w_7_0 ∧
  0 ≤ w_2_0 ∧
  w_2_0 < 2 ∧
  2 = 2 ∧
  MxxRuntime.select w_2_0 [w_5_0, w_7_0] w_8_0 ∧
  MxxRuntime.gadgetDecomposeRuns backend 4096 25 w_8_0 w_9_0 ∧
  MxxRuntime.compactCenteredRebaseRuns 2048 w_9_0 w_10_0 ∧
  0 ≤ 0 ∧
  0 < 1 ∧
  1 ≤ 1 ∧
  (25) ≠ 0 ∧
  (25) ≠ 0 ∧
  0 ≤ (Int.fmod ((Int.ofNat i_3)) (25)) ∧
  (Int.fmod ((Int.ofNat i_3)) (25)) < (1 + (Int.fmod ((Int.ofNat i_3)) (25))) ∧
  (1 + (Int.fmod ((Int.ofNat i_3)) (25))) ≤ 25 ∧
  MxxRuntime.sliceMatrix w_13_0 0 1 (Int.fmod ((Int.ofNat i_3)) (25)) (1 + (Int.fmod ((Int.ofNat i_3)) (25))) w_14_0 ∧
  0 ≤ 0 ∧
  0 < 1 ∧
  1 ≤ 1 ∧
  (25) ≠ 0 ∧
  (25) ≠ 0 ∧
  0 ≤ (Int.fmod ((Int.ofNat i_3)) (25)) ∧
  (Int.fmod ((Int.ofNat i_3)) (25)) < (1 + (Int.fmod ((Int.ofNat i_3)) (25))) ∧
  (1 + (Int.fmod ((Int.ofNat i_3)) (25))) ≤ 25 ∧
  MxxRuntime.sliceMatrix w_15_0 0 1 (Int.fmod ((Int.ofNat i_3)) (25)) (1 + (Int.fmod ((Int.ofNat i_3)) (25))) w_16_0 ∧
  0 ≤ w_2_0 ∧
  w_2_0 < 2 ∧
  2 = 2 ∧
  MxxRuntime.select w_2_0 [w_14_0, w_16_0] w_17_0 ∧
  MxxRuntime.gadgetDecomposeRuns backend 4096 25 w_17_0 w_18_0

abbrev scope_826.constraints_1 (hashModel : MxxRuntime.HashModel) (i_0 : Nat) (i_1 : Nat) (i_2 : Nat) (i_3 : Nat) (w_3_0 : ByteArray) (w_4_0 : mxxMat1) (w_5_0 : mxxMat3) (w_6_0 : mxxMat1) : Prop :=
  (Int.fmod ((Int.ofNat i_3)) (25)) < (1 + (Int.fmod ((Int.ofNat i_3)) (25))) ∧
  (1 + (Int.fmod ((Int.ofNat i_3)) (25))) ≤ 25 ∧
  MxxRuntime.sliceMatrix w_4_0 0 1 (Int.fmod ((Int.ofNat i_3)) (25)) (1 + (Int.fmod ((Int.ofNat i_3)) (25))) w_5_0 ∧
  (5500) ≠ 0 ∧
  (5500) ≠ 0 ∧
  (5) ≠ 0 ∧
  (25) ≠ 0 ∧
  (5500) ≠ 0 ∧
  (5) ≠ 0 ∧
  (5500) ≠ 0 ∧
  (5) ≠ 0 ∧
  (25) ≠ 0 ∧
  (44000) ≠ 0 ∧
  (5500) ≠ 0 ∧
  (5500) ≠ 0 ∧
  (5) ≠ 0 ∧
  (25) ≠ 0 ∧
  (5500) ≠ 0 ∧
  (5) ≠ 0 ∧
  (5500) ≠ 0 ∧
  (5) ≠ 0 ∧
  (25) ≠ 0 ∧
  (44000) ≠ 0 ∧
  (2) ≠ 0 ∧
  (2) ≠ 0 ∧
  MxxRuntime.hashSample (hashModel) ([114, 110, 115, 45, 98, 103, 103, 47, 114, 104, 115, 47, 82, 104, 115, 73, 100, 40, 54, 41, 47, 49, 47, 50]) ([.bytes [112, 97, 114, 97, 109, 101, 116, 101, 114, 115], .decimal (mxxNat4), .bytes [112, 114, 111, 103, 114, 97, 109], .decimal (mxxNat6), .bytes [109, 101, 109, 98, 101, 114], .integer (((2 * (Int.fdiv ((((((1 + (Int.ofNat i_2)) + (5000 * (Int.fdiv (44000) (5500)))) + ((125 * (Int.fdiv (44000) (5500))) * (Int.fdiv ((Int.fdiv ((Int.ofNat i_1)) (5))) (25)))) + ((25 * (Int.fdiv (44000) (5500))) * (Int.fmod ((Int.ofNat i_1)) (5)))) + ((Int.fdiv (44000) (5500)) * (Int.fmod ((Int.fdiv ((Int.ofNat i_1)) (5))) (25))))) (44000))) + (2 * (Int.fmod ((((((1 + (Int.ofNat i_2)) + (5000 * (Int.fdiv (44000) (5500)))) + ((125 * (Int.fdiv (44000) (5500))) * (Int.fdiv ((Int.fdiv ((Int.ofNat i_1)) (5))) (25)))) + ((25 * (Int.fdiv (44000) (5500))) * (Int.fmod ((Int.ofNat i_1)) (5)))) + ((Int.fdiv (44000) (5500)) * (Int.fmod ((Int.fdiv ((Int.ofNat i_1)) (5))) (25))))) (44000))))), .bytes [100, 111, 109, 97, 105, 110], .u64Le ((Int.fdiv ((Int.ofNat i_0)) (2))), .u64Le ((Int.fmod ((Int.ofNat i_0)) (2))), .bytes [99, 111, 109, 112, 111, 110, 101, 110, 116], .u64Le (1)]) (w_3_0) w_6_0 ∧
  0 ≤ 0 ∧
  0 < 1 ∧
  1 ≤ 1 ∧
  (25) ≠ 0 ∧
  (25) ≠ 0 ∧
  0 ≤ (Int.fmod ((Int.ofNat i_3)) (25))

abbrev scope_826.constraints_0 (hashModel : MxxRuntime.HashModel) (i_0 : Nat) (i_1 : Nat) (i_2 : Nat) (i_3 : Nat) (w_3_0 : ByteArray) (w_4_0 : mxxMat1) : Prop :=
  0 ≤ ((Int.ofNat i_3)) ∧
  ((Int.ofNat i_3)) < 50 ∧
  (25) ≠ 0 ∧
  (5500) ≠ 0 ∧
  (5500) ≠ 0 ∧
  (5) ≠ 0 ∧
  (25) ≠ 0 ∧
  (5500) ≠ 0 ∧
  (5) ≠ 0 ∧
  (5500) ≠ 0 ∧
  (5) ≠ 0 ∧
  (25) ≠ 0 ∧
  (44000) ≠ 0 ∧
  (5500) ≠ 0 ∧
  (5500) ≠ 0 ∧
  (5) ≠ 0 ∧
  (25) ≠ 0 ∧
  (5500) ≠ 0 ∧
  (5) ≠ 0 ∧
  (5500) ≠ 0 ∧
  (5) ≠ 0 ∧
  (25) ≠ 0 ∧
  (44000) ≠ 0 ∧
  (2) ≠ 0 ∧
  (2) ≠ 0 ∧
  MxxRuntime.hashSample (hashModel) ([114, 110, 115, 45, 98, 103, 103, 47, 114, 104, 115, 47, 82, 104, 115, 73, 100, 40, 54, 41, 47, 49, 47, 50]) ([.bytes [112, 97, 114, 97, 109, 101, 116, 101, 114, 115], .decimal (mxxNat4), .bytes [112, 114, 111, 103, 114, 97, 109], .decimal (mxxNat6), .bytes [109, 101, 109, 98, 101, 114], .integer (((2 * (Int.fdiv ((((((1 + (Int.ofNat i_2)) + (5000 * (Int.fdiv (44000) (5500)))) + ((125 * (Int.fdiv (44000) (5500))) * (Int.fdiv ((Int.fdiv ((Int.ofNat i_1)) (5))) (25)))) + ((25 * (Int.fdiv (44000) (5500))) * (Int.fmod ((Int.ofNat i_1)) (5)))) + ((Int.fdiv (44000) (5500)) * (Int.fmod ((Int.fdiv ((Int.ofNat i_1)) (5))) (25))))) (44000))) + (2 * (Int.fmod ((((((1 + (Int.ofNat i_2)) + (5000 * (Int.fdiv (44000) (5500)))) + ((125 * (Int.fdiv (44000) (5500))) * (Int.fdiv ((Int.fdiv ((Int.ofNat i_1)) (5))) (25)))) + ((25 * (Int.fdiv (44000) (5500))) * (Int.fmod ((Int.ofNat i_1)) (5)))) + ((Int.fdiv (44000) (5500)) * (Int.fmod ((Int.fdiv ((Int.ofNat i_1)) (5))) (25))))) (44000))))), .bytes [100, 111, 109, 97, 105, 110], .u64Le ((Int.fdiv ((Int.ofNat i_0)) (2))), .u64Le ((Int.fmod ((Int.ofNat i_0)) (2))), .bytes [99, 111, 109, 112, 111, 110, 101, 110, 116], .u64Le (0)]) (w_3_0) w_4_0 ∧
  0 ≤ 0 ∧
  0 < 1 ∧
  1 ≤ 1 ∧
  (25) ≠ 0 ∧
  (25) ≠ 0 ∧
  0 ≤ (Int.fmod ((Int.ofNat i_3)) (25))

def scope_826 (backend : MxxRuntime.BackendContext) (hashModel : MxxRuntime.HashModel) (params : Params) (i_0 : Nat) (i_1 : Nat) (i_2 : Nat) (i_3 : Nat) (inputs : mxxMat1 × ByteArray × mxxMat1 × mxxMat1 × mxxMat1 × mxxMat1 × mxxMat1 × Unit) (outputs : mxxMat2 × mxxMat2 × Unit) : Prop :=
  let _params := params
  let _backend := backend
  let w_1_0 : mxxMat1 := inputs.1
  let w_3_0 : ByteArray := inputs.2.1
  let w_12_0 : mxxMat1 := inputs.2.2.1
  let w_13_0 : mxxMat1 := inputs.2.2.2.1
  let w_15_0 : mxxMat1 := inputs.2.2.2.2.1
  let w_23_0 : mxxMat1 := inputs.2.2.2.2.2.1
  let w_25_0 : mxxMat1 := inputs.2.2.2.2.2.2.1
  let w_0_0 : mxxMat2 := (MxxRuntime.unitRow ((Int.ofNat i_3)) : mxxMat2)
  let w_2_0 : Int := (Int.fdiv ((Int.ofNat i_3)) (25))
  ∃ (w_4_0 : mxxMat1),
    ∃ (w_5_0 : mxxMat3),
      ∃ (w_6_0 : mxxMat1),
        ∃ (w_7_0 : mxxMat3),
          ∃ (w_8_0 : mxxMat3),
            ∃ (w_9_0 : mxxMat4),
              ∃ (w_10_0 : mxxMat4),
                let w_11_0 : mxxMat3 := MxxRuntime.matrixMul w_1_0 w_10_0
                ∃ (w_14_0 : mxxMat3),
                  ∃ (w_16_0 : mxxMat3),
                    ∃ (w_17_0 : mxxMat3),
                      ∃ (w_18_0 : mxxMat4),
                        ∃ (w_19_0 : mxxMat4),
                          let w_20_0 : mxxMat3 := MxxRuntime.matrixMul w_12_0 w_19_0
                          let w_21_0 : mxxMat3 := MxxRuntime.matrixAdd w_11_0 w_20_0
                          ∃ (w_22_0 : mxxMat2),
                            let w_24_0 : mxxMat3 := MxxRuntime.matrixMul w_23_0 w_10_0
                            let w_26_0 : mxxMat3 := MxxRuntime.matrixMul w_25_0 w_19_0
                            let w_27_0 : mxxMat3 := MxxRuntime.matrixAdd w_24_0 w_26_0
                            ∃ (w_28_0 : mxxMat2),
                              scope_826.constraints_0 hashModel i_0 i_1 i_2 i_3 w_3_0 w_4_0 ∧
    scope_826.constraints_1 hashModel i_0 i_1 i_2 i_3 w_3_0 w_4_0 w_5_0 w_6_0 ∧
    scope_826.constraints_2 backend i_3 w_13_0 w_15_0 w_2_0 w_5_0 w_6_0 w_7_0 w_8_0 w_9_0 w_10_0 w_14_0 w_16_0 w_17_0 w_18_0 ∧
    scope_826.constraints_3 w_0_0 w_18_0 w_19_0 w_21_0 w_22_0 w_27_0 w_28_0 outputs

abbrev scope_1552.constraints_0 (w_1_0 : Fin 50 → mxxMat2) (w_8_0 : Fin 50 → mxxMat2) (w_4_0 : Int) (w_5_0 : mxxMat2) (w_6_0 : mxxMat2) (w_9_0 : mxxMat2) (w_10_0 : mxxMat2) (outputs : mxxMat2 × mxxMat2 × Unit) : Prop :=
  0 ≤ w_4_0 ∧
  w_4_0 < 50 ∧
  MxxRuntime.familyGetDynamic w_1_0 w_4_0 w_5_0 ∧
  0 ≤ w_4_0 ∧
  w_4_0 < 50 ∧
  MxxRuntime.familyGetDynamic w_8_0 w_4_0 w_9_0 ∧
  outputs = (w_6_0, (w_10_0, ()))

def scope_1552 (backend : MxxRuntime.BackendContext) (_ : MxxRuntime.HashModel) (params : Params) (_ : Nat) (_ : Nat) (_ : Nat) (i_3 : Nat) (inputs : mxxMat2 × mxxMat2 × (Fin 50 → mxxMat2) × (Fin 50 → mxxMat2) × Unit) (outputs : mxxMat2 × mxxMat2 × Unit) : Prop :=
  let _params := params
  let _backend := backend
  let w_0_0 : mxxMat2 := inputs.1
  let w_7_0 : mxxMat2 := inputs.2.1
  let w_1_0 : Fin 50 → mxxMat2 := inputs.2.2.1
  let w_8_0 : Fin 50 → mxxMat2 := inputs.2.2.2.1
  let w_2_0 : Int := (Int.ofNat i_3)
  let w_3_0 : Int := 2
  let w_4_0 : Int := (w_2_0 + w_3_0)
  ∃ (w_5_0 : mxxMat2),
    let w_6_0 : mxxMat2 := MxxRuntime.matrixAdd w_0_0 w_5_0
    ∃ (w_9_0 : mxxMat2),
      let w_10_0 : mxxMat2 := MxxRuntime.matrixAdd w_7_0 w_9_0
      scope_1552.constraints_0 w_1_0 w_8_0 w_4_0 w_5_0 w_6_0 w_9_0 w_10_0 outputs

abbrev scope_935.constraints_1 (backend : MxxRuntime.BackendContext) (hashModel : MxxRuntime.HashModel) (i_0 : Nat) (i_4 : Nat) (w_1_0 : ByteArray) (w_2_0 : Int) (w_14_0 : mxxMat1) (w_16_0 : mxxMat1) (w_0_0 : mxxMat2) (w_4_0 : Int) (w_15_0 : mxxMat3) (w_17_0 : mxxMat3) (w_18_0 : mxxMat3) (w_19_0 : mxxMat4) (w_20_0 : mxxMat4) (w_22_0 : mxxMat3) (w_23_0 : mxxMat2) (w_24_0 : mxxMat1) (w_26_0 : mxxMat1) (w_28_0 : mxxMat3) (w_29_0 : mxxMat2) (outputs : mxxMat2 × mxxMat2 × Unit) : Prop :=
  0 < 1 ∧
  1 ≤ 1 ∧
  (25) ≠ 0 ∧
  (25) ≠ 0 ∧
  0 ≤ (Int.fmod ((Int.ofNat i_4)) (25)) ∧
  (Int.fmod ((Int.ofNat i_4)) (25)) < (1 + (Int.fmod ((Int.ofNat i_4)) (25))) ∧
  (1 + (Int.fmod ((Int.ofNat i_4)) (25))) ≤ 25 ∧
  MxxRuntime.sliceMatrix w_14_0 0 1 (Int.fmod ((Int.ofNat i_4)) (25)) (1 + (Int.fmod ((Int.ofNat i_4)) (25))) w_15_0 ∧
  0 ≤ 0 ∧
  0 < 1 ∧
  1 ≤ 1 ∧
  (25) ≠ 0 ∧
  (25) ≠ 0 ∧
  0 ≤ (Int.fmod ((Int.ofNat i_4)) (25)) ∧
  (Int.fmod ((Int.ofNat i_4)) (25)) < (1 + (Int.fmod ((Int.ofNat i_4)) (25))) ∧
  (1 + (Int.fmod ((Int.ofNat i_4)) (25))) ≤ 25 ∧
  MxxRuntime.sliceMatrix w_16_0 0 1 (Int.fmod ((Int.ofNat i_4)) (25)) (1 + (Int.fmod ((Int.ofNat i_4)) (25))) w_17_0 ∧
  0 ≤ w_4_0 ∧
  w_4_0 < 2 ∧
  2 = 2 ∧
  MxxRuntime.select w_4_0 [w_15_0, w_17_0] w_18_0 ∧
  MxxRuntime.gadgetDecomposeRuns backend 4096 25 w_18_0 w_19_0 ∧
  MxxRuntime.compactCenteredRebaseRuns 2048 w_19_0 w_20_0 ∧
  MxxRuntime.tensorRuns w_0_0 w_22_0 w_23_0 ∧
  (2) ≠ 0 ∧
  MxxRuntime.hashSample (hashModel) ([114, 110, 115, 45, 98, 103, 103, 47, 114, 111, 111, 116, 45, 105, 110, 112, 117, 116, 47, 100, 105, 111, 50, 47, 108, 97, 98, 101, 108, 45, 48]) ([.bytes [109, 101, 109, 98, 101, 114], .integer w_2_0, .bytes [100, 111, 109, 97, 105, 110], .u64Le ((Int.fdiv ((Int.ofNat i_0)) (2))), .bytes [99, 111, 109, 112, 111, 110, 101, 110, 116], .u64Le (2)]) (w_1_0) w_24_0 ∧
  (2) ≠ 0 ∧
  MxxRuntime.hashSample (hashModel) ([114, 110, 115, 45, 98, 103, 103, 47, 114, 111, 111, 116, 45, 105, 110, 112, 117, 116, 47, 100, 105, 111, 50, 47, 108, 97, 98, 101, 108, 45, 48]) ([.bytes [109, 101, 109, 98, 101, 114], .integer w_2_0, .bytes [100, 111, 109, 97, 105, 110], .u64Le ((Int.fdiv ((Int.ofNat i_0)) (2))), .bytes [99, 111, 109, 112, 111, 110, 101, 110, 116], .u64Le (3)]) (w_1_0) w_26_0 ∧
  MxxRuntime.tensorRuns w_0_0 w_28_0 w_29_0 ∧
  outputs = (w_23_0, (w_29_0, ()))

abbrev scope_935.constraints_0 (backend : MxxRuntime.BackendContext) (hashModel : MxxRuntime.HashModel) (i_0 : Nat) (i_4 : Nat) (w_1_0 : ByteArray) (w_2_0 : Int) (w_5_0 : mxxMat1) (w_7_0 : mxxMat1) (w_3_0 : mxxMat1) (w_4_0 : Int) (w_6_0 : mxxMat3) (w_8_0 : mxxMat3) (w_9_0 : mxxMat3) (w_10_0 : mxxMat4) (w_11_0 : mxxMat4) (w_13_0 : mxxMat1) : Prop :=
  0 ≤ ((Int.ofNat i_4)) ∧
  ((Int.ofNat i_4)) < 50 ∧
  (2) ≠ 0 ∧
  MxxRuntime.hashSample (hashModel) ([114, 110, 115, 45, 98, 103, 103, 47, 114, 111, 111, 116, 45, 105, 110, 112, 117, 116, 47, 100, 105, 111, 50, 47, 108, 97, 98, 101, 108, 45, 48]) ([.bytes [109, 101, 109, 98, 101, 114], .integer w_2_0, .bytes [100, 111, 109, 97, 105, 110], .u64Le ((Int.fdiv ((Int.ofNat i_0)) (2))), .bytes [99, 111, 109, 112, 111, 110, 101, 110, 116], .u64Le (0)]) (w_1_0) w_3_0 ∧
  (25) ≠ 0 ∧
  0 ≤ 0 ∧
  0 < 1 ∧
  1 ≤ 1 ∧
  (25) ≠ 0 ∧
  (25) ≠ 0 ∧
  0 ≤ (Int.fmod ((Int.ofNat i_4)) (25)) ∧
  (Int.fmod ((Int.ofNat i_4)) (25)) < (1 + (Int.fmod ((Int.ofNat i_4)) (25))) ∧
  (1 + (Int.fmod ((Int.ofNat i_4)) (25))) ≤ 25 ∧
  MxxRuntime.sliceMatrix w_5_0 0 1 (Int.fmod ((Int.ofNat i_4)) (25)) (1 + (Int.fmod ((Int.ofNat i_4)) (25))) w_6_0 ∧
  0 ≤ 0 ∧
  0 < 1 ∧
  1 ≤ 1 ∧
  (25) ≠ 0 ∧
  (25) ≠ 0 ∧
  0 ≤ (Int.fmod ((Int.ofNat i_4)) (25)) ∧
  (Int.fmod ((Int.ofNat i_4)) (25)) < (1 + (Int.fmod ((Int.ofNat i_4)) (25))) ∧
  (1 + (Int.fmod ((Int.ofNat i_4)) (25))) ≤ 25 ∧
  MxxRuntime.sliceMatrix w_7_0 0 1 (Int.fmod ((Int.ofNat i_4)) (25)) (1 + (Int.fmod ((Int.ofNat i_4)) (25))) w_8_0 ∧
  0 ≤ w_4_0 ∧
  w_4_0 < 2 ∧
  2 = 2 ∧
  MxxRuntime.select w_4_0 [w_6_0, w_8_0] w_9_0 ∧
  MxxRuntime.gadgetDecomposeRuns backend 4096 25 w_9_0 w_10_0 ∧
  MxxRuntime.compactCenteredRebaseRuns 2048 w_10_0 w_11_0 ∧
  (2) ≠ 0 ∧
  MxxRuntime.hashSample (hashModel) ([114, 110, 115, 45, 98, 103, 103, 47, 114, 111, 111, 116, 45, 105, 110, 112, 117, 116, 47, 100, 105, 111, 50, 47, 108, 97, 98, 101, 108, 45, 48]) ([.bytes [109, 101, 109, 98, 101, 114], .integer w_2_0, .bytes [100, 111, 109, 97, 105, 110], .u64Le ((Int.fdiv ((Int.ofNat i_0)) (2))), .bytes [99, 111, 109, 112, 111, 110, 101, 110, 116], .u64Le (1)]) (w_1_0) w_13_0 ∧
  0 ≤ 0

def scope_935 (backend : MxxRuntime.BackendContext) (hashModel : MxxRuntime.HashModel) (params : Params) (i_0 : Nat) (_ : Nat) (_ : Nat) (_ : Nat) (i_4 : Nat) (inputs : ByteArray × Int × mxxMat1 × mxxMat1 × mxxMat1 × mxxMat1 × Unit) (outputs : mxxMat2 × mxxMat2 × Unit) : Prop :=
  let _params := params
  let _backend := backend
  let w_1_0 : ByteArray := inputs.1
  let w_2_0 : Int := inputs.2.1
  let w_5_0 : mxxMat1 := inputs.2.2.1
  let w_7_0 : mxxMat1 := inputs.2.2.2.1
  let w_14_0 : mxxMat1 := inputs.2.2.2.2.1
  let w_16_0 : mxxMat1 := inputs.2.2.2.2.2.1
  let w_0_0 : mxxMat2 := (MxxRuntime.unitRow ((Int.ofNat i_4)) : mxxMat2)
  ∃ (w_3_0 : mxxMat1),
    let w_4_0 : Int := (Int.fdiv ((Int.ofNat i_4)) (25))
    ∃ (w_6_0 : mxxMat3),
      ∃ (w_8_0 : mxxMat3),
        ∃ (w_9_0 : mxxMat3),
          ∃ (w_10_0 : mxxMat4),
            ∃ (w_11_0 : mxxMat4),
              let w_12_0 : mxxMat3 := MxxRuntime.matrixMul w_3_0 w_11_0
              ∃ (w_13_0 : mxxMat1),
                ∃ (w_15_0 : mxxMat3),
                  ∃ (w_17_0 : mxxMat3),
                    ∃ (w_18_0 : mxxMat3),
                      ∃ (w_19_0 : mxxMat4),
                        ∃ (w_20_0 : mxxMat4),
                          let w_21_0 : mxxMat3 := MxxRuntime.matrixMul w_13_0 w_20_0
                          let w_22_0 : mxxMat3 := MxxRuntime.matrixAdd w_12_0 w_21_0
                          ∃ (w_23_0 : mxxMat2),
                            ∃ (w_24_0 : mxxMat1),
                              let w_25_0 : mxxMat3 := MxxRuntime.matrixMul w_24_0 w_11_0
                              ∃ (w_26_0 : mxxMat1),
                                let w_27_0 : mxxMat3 := MxxRuntime.matrixMul w_26_0 w_20_0
                                let w_28_0 : mxxMat3 := MxxRuntime.matrixAdd w_25_0 w_27_0
                                ∃ (w_29_0 : mxxMat2),
                                  scope_935.constraints_0 backend hashModel i_0 i_4 w_1_0 w_2_0 w_5_0 w_7_0 w_3_0 w_4_0 w_6_0 w_8_0 w_9_0 w_10_0 w_11_0 w_13_0 ∧
    scope_935.constraints_1 backend hashModel i_0 i_4 w_1_0 w_2_0 w_14_0 w_16_0 w_0_0 w_4_0 w_15_0 w_17_0 w_18_0 w_19_0 w_20_0 w_22_0 w_23_0 w_24_0 w_26_0 w_28_0 w_29_0 outputs

abbrev scope_1663.constraints_0 (w_1_0 : Fin 50 → mxxMat2) (w_8_0 : Fin 50 → mxxMat2) (w_4_0 : Int) (w_5_0 : mxxMat2) (w_6_0 : mxxMat2) (w_9_0 : mxxMat2) (w_10_0 : mxxMat2) (outputs : mxxMat2 × mxxMat2 × Unit) : Prop :=
  0 ≤ w_4_0 ∧
  w_4_0 < 50 ∧
  MxxRuntime.familyGetDynamic w_1_0 w_4_0 w_5_0 ∧
  0 ≤ w_4_0 ∧
  w_4_0 < 50 ∧
  MxxRuntime.familyGetDynamic w_8_0 w_4_0 w_9_0 ∧
  outputs = (w_6_0, (w_10_0, ()))

def scope_1663 (backend : MxxRuntime.BackendContext) (_ : MxxRuntime.HashModel) (params : Params) (_ : Nat) (_ : Nat) (_ : Nat) (_ : Nat) (i_4 : Nat) (inputs : mxxMat2 × mxxMat2 × (Fin 50 → mxxMat2) × (Fin 50 → mxxMat2) × Unit) (outputs : mxxMat2 × mxxMat2 × Unit) : Prop :=
  let _params := params
  let _backend := backend
  let w_0_0 : mxxMat2 := inputs.1
  let w_7_0 : mxxMat2 := inputs.2.1
  let w_1_0 : Fin 50 → mxxMat2 := inputs.2.2.1
  let w_8_0 : Fin 50 → mxxMat2 := inputs.2.2.2.1
  let w_2_0 : Int := (Int.ofNat i_4)
  let w_3_0 : Int := 2
  let w_4_0 : Int := (w_2_0 + w_3_0)
  ∃ (w_5_0 : mxxMat2),
    let w_6_0 : mxxMat2 := MxxRuntime.matrixAdd w_0_0 w_5_0
    ∃ (w_9_0 : mxxMat2),
      let w_10_0 : mxxMat2 := MxxRuntime.matrixAdd w_7_0 w_9_0
      scope_1663.constraints_0 w_1_0 w_8_0 w_4_0 w_5_0 w_6_0 w_9_0 w_10_0 outputs

abbrev scope_936.constraints_3 (w_0_0 : mxxMat2) (w_18_0 : mxxMat4) (w_19_0 : mxxMat4) (w_21_0 : mxxMat3) (w_22_0 : mxxMat2) (w_27_0 : mxxMat3) (w_28_0 : mxxMat2) (outputs : mxxMat2 × mxxMat2 × Unit) : Prop :=
  MxxRuntime.compactCenteredRebaseRuns 2048 w_18_0 w_19_0 ∧
  MxxRuntime.tensorRuns w_0_0 w_21_0 w_22_0 ∧
  MxxRuntime.tensorRuns w_0_0 w_27_0 w_28_0 ∧
  outputs = (w_22_0, (w_28_0, ()))

abbrev scope_936.constraints_2 (backend : MxxRuntime.BackendContext) (i_4 : Nat) (w_13_0 : mxxMat1) (w_15_0 : mxxMat1) (w_2_0 : Int) (w_5_0 : mxxMat3) (w_6_0 : mxxMat1) (w_7_0 : mxxMat3) (w_8_0 : mxxMat3) (w_9_0 : mxxMat4) (w_10_0 : mxxMat4) (w_14_0 : mxxMat3) (w_16_0 : mxxMat3) (w_17_0 : mxxMat3) (w_18_0 : mxxMat4) : Prop :=
  (Int.fmod ((Int.ofNat i_4)) (25)) < (1 + (Int.fmod ((Int.ofNat i_4)) (25))) ∧
  (1 + (Int.fmod ((Int.ofNat i_4)) (25))) ≤ 25 ∧
  MxxRuntime.sliceMatrix w_6_0 0 1 (Int.fmod ((Int.ofNat i_4)) (25)) (1 + (Int.fmod ((Int.ofNat i_4)) (25))) w_7_0 ∧
  0 ≤ w_2_0 ∧
  w_2_0 < 2 ∧
  2 = 2 ∧
  MxxRuntime.select w_2_0 [w_5_0, w_7_0] w_8_0 ∧
  MxxRuntime.gadgetDecomposeRuns backend 4096 25 w_8_0 w_9_0 ∧
  MxxRuntime.compactCenteredRebaseRuns 2048 w_9_0 w_10_0 ∧
  0 ≤ 0 ∧
  0 < 1 ∧
  1 ≤ 1 ∧
  (25) ≠ 0 ∧
  (25) ≠ 0 ∧
  0 ≤ (Int.fmod ((Int.ofNat i_4)) (25)) ∧
  (Int.fmod ((Int.ofNat i_4)) (25)) < (1 + (Int.fmod ((Int.ofNat i_4)) (25))) ∧
  (1 + (Int.fmod ((Int.ofNat i_4)) (25))) ≤ 25 ∧
  MxxRuntime.sliceMatrix w_13_0 0 1 (Int.fmod ((Int.ofNat i_4)) (25)) (1 + (Int.fmod ((Int.ofNat i_4)) (25))) w_14_0 ∧
  0 ≤ 0 ∧
  0 < 1 ∧
  1 ≤ 1 ∧
  (25) ≠ 0 ∧
  (25) ≠ 0 ∧
  0 ≤ (Int.fmod ((Int.ofNat i_4)) (25)) ∧
  (Int.fmod ((Int.ofNat i_4)) (25)) < (1 + (Int.fmod ((Int.ofNat i_4)) (25))) ∧
  (1 + (Int.fmod ((Int.ofNat i_4)) (25))) ≤ 25 ∧
  MxxRuntime.sliceMatrix w_15_0 0 1 (Int.fmod ((Int.ofNat i_4)) (25)) (1 + (Int.fmod ((Int.ofNat i_4)) (25))) w_16_0 ∧
  0 ≤ w_2_0 ∧
  w_2_0 < 2 ∧
  2 = 2 ∧
  MxxRuntime.select w_2_0 [w_14_0, w_16_0] w_17_0 ∧
  MxxRuntime.gadgetDecomposeRuns backend 4096 25 w_17_0 w_18_0

abbrev scope_936.constraints_1 (hashModel : MxxRuntime.HashModel) (i_0 : Nat) (i_1 : Nat) (i_2 : Nat) (i_3 : Nat) (i_4 : Nat) (w_3_0 : ByteArray) (w_4_0 : mxxMat1) (w_5_0 : mxxMat3) (w_6_0 : mxxMat1) : Prop :=
  (Int.fmod ((Int.ofNat i_4)) (25)) < (1 + (Int.fmod ((Int.ofNat i_4)) (25))) ∧
  (1 + (Int.fmod ((Int.ofNat i_4)) (25))) ≤ 25 ∧
  MxxRuntime.sliceMatrix w_4_0 0 1 (Int.fmod ((Int.ofNat i_4)) (25)) (1 + (Int.fmod ((Int.ofNat i_4)) (25))) w_5_0 ∧
  (5500) ≠ 0 ∧
  (5500) ≠ 0 ∧
  (5) ≠ 0 ∧
  (25) ≠ 0 ∧
  (5500) ≠ 0 ∧
  (5) ≠ 0 ∧
  (5500) ≠ 0 ∧
  (5) ≠ 0 ∧
  (25) ≠ 0 ∧
  (44000) ≠ 0 ∧
  (5500) ≠ 0 ∧
  (5500) ≠ 0 ∧
  (5) ≠ 0 ∧
  (25) ≠ 0 ∧
  (5500) ≠ 0 ∧
  (5) ≠ 0 ∧
  (5500) ≠ 0 ∧
  (5) ≠ 0 ∧
  (25) ≠ 0 ∧
  (44000) ≠ 0 ∧
  (2) ≠ 0 ∧
  (2) ≠ 0 ∧
  MxxRuntime.hashSample (hashModel) ([114, 110, 115, 45, 98, 103, 103, 47, 114, 104, 115, 47, 82, 104, 115, 73, 100, 40, 54, 41, 47, 49, 47, 50]) ([.bytes [112, 97, 114, 97, 109, 101, 116, 101, 114, 115], .decimal (mxxNat4), .bytes [112, 114, 111, 103, 114, 97, 109], .decimal (mxxNat6), .bytes [109, 101, 109, 98, 101, 114], .integer ((((1 + (Int.ofNat i_3)) + (2 * (Int.fdiv ((((((1 + (Int.ofNat i_2)) + (5000 * (Int.fdiv (44000) (5500)))) + ((125 * (Int.fdiv (44000) (5500))) * (Int.fdiv ((Int.fdiv ((Int.ofNat i_1)) (5))) (25)))) + ((25 * (Int.fdiv (44000) (5500))) * (Int.fmod ((Int.ofNat i_1)) (5)))) + ((Int.fdiv (44000) (5500)) * (Int.fmod ((Int.fdiv ((Int.ofNat i_1)) (5))) (25))))) (44000)))) + (2 * (Int.fmod ((((((1 + (Int.ofNat i_2)) + (5000 * (Int.fdiv (44000) (5500)))) + ((125 * (Int.fdiv (44000) (5500))) * (Int.fdiv ((Int.fdiv ((Int.ofNat i_1)) (5))) (25)))) + ((25 * (Int.fdiv (44000) (5500))) * (Int.fmod ((Int.ofNat i_1)) (5)))) + ((Int.fdiv (44000) (5500)) * (Int.fmod ((Int.fdiv ((Int.ofNat i_1)) (5))) (25))))) (44000))))), .bytes [100, 111, 109, 97, 105, 110], .u64Le ((Int.fdiv ((Int.ofNat i_0)) (2))), .u64Le ((Int.fmod ((Int.ofNat i_0)) (2))), .bytes [99, 111, 109, 112, 111, 110, 101, 110, 116], .u64Le (1)]) (w_3_0) w_6_0 ∧
  0 ≤ 0 ∧
  0 < 1 ∧
  1 ≤ 1 ∧
  (25) ≠ 0 ∧
  (25) ≠ 0 ∧
  0 ≤ (Int.fmod ((Int.ofNat i_4)) (25))

abbrev scope_936.constraints_0 (hashModel : MxxRuntime.HashModel) (i_0 : Nat) (i_1 : Nat) (i_2 : Nat) (i_3 : Nat) (i_4 : Nat) (w_3_0 : ByteArray) (w_4_0 : mxxMat1) : Prop :=
  0 ≤ ((Int.ofNat i_4)) ∧
  ((Int.ofNat i_4)) < 50 ∧
  (25) ≠ 0 ∧
  (5500) ≠ 0 ∧
  (5500) ≠ 0 ∧
  (5) ≠ 0 ∧
  (25) ≠ 0 ∧
  (5500) ≠ 0 ∧
  (5) ≠ 0 ∧
  (5500) ≠ 0 ∧
  (5) ≠ 0 ∧
  (25) ≠ 0 ∧
  (44000) ≠ 0 ∧
  (5500) ≠ 0 ∧
  (5500) ≠ 0 ∧
  (5) ≠ 0 ∧
  (25) ≠ 0 ∧
  (5500) ≠ 0 ∧
  (5) ≠ 0 ∧
  (5500) ≠ 0 ∧
  (5) ≠ 0 ∧
  (25) ≠ 0 ∧
  (44000) ≠ 0 ∧
  (2) ≠ 0 ∧
  (2) ≠ 0 ∧
  MxxRuntime.hashSample (hashModel) ([114, 110, 115, 45, 98, 103, 103, 47, 114, 104, 115, 47, 82, 104, 115, 73, 100, 40, 54, 41, 47, 49, 47, 50]) ([.bytes [112, 97, 114, 97, 109, 101, 116, 101, 114, 115], .decimal (mxxNat4), .bytes [112, 114, 111, 103, 114, 97, 109], .decimal (mxxNat6), .bytes [109, 101, 109, 98, 101, 114], .integer ((((1 + (Int.ofNat i_3)) + (2 * (Int.fdiv ((((((1 + (Int.ofNat i_2)) + (5000 * (Int.fdiv (44000) (5500)))) + ((125 * (Int.fdiv (44000) (5500))) * (Int.fdiv ((Int.fdiv ((Int.ofNat i_1)) (5))) (25)))) + ((25 * (Int.fdiv (44000) (5500))) * (Int.fmod ((Int.ofNat i_1)) (5)))) + ((Int.fdiv (44000) (5500)) * (Int.fmod ((Int.fdiv ((Int.ofNat i_1)) (5))) (25))))) (44000)))) + (2 * (Int.fmod ((((((1 + (Int.ofNat i_2)) + (5000 * (Int.fdiv (44000) (5500)))) + ((125 * (Int.fdiv (44000) (5500))) * (Int.fdiv ((Int.fdiv ((Int.ofNat i_1)) (5))) (25)))) + ((25 * (Int.fdiv (44000) (5500))) * (Int.fmod ((Int.ofNat i_1)) (5)))) + ((Int.fdiv (44000) (5500)) * (Int.fmod ((Int.fdiv ((Int.ofNat i_1)) (5))) (25))))) (44000))))), .bytes [100, 111, 109, 97, 105, 110], .u64Le ((Int.fdiv ((Int.ofNat i_0)) (2))), .u64Le ((Int.fmod ((Int.ofNat i_0)) (2))), .bytes [99, 111, 109, 112, 111, 110, 101, 110, 116], .u64Le (0)]) (w_3_0) w_4_0 ∧
  0 ≤ 0 ∧
  0 < 1 ∧
  1 ≤ 1 ∧
  (25) ≠ 0 ∧
  (25) ≠ 0 ∧
  0 ≤ (Int.fmod ((Int.ofNat i_4)) (25))

def scope_936 (backend : MxxRuntime.BackendContext) (hashModel : MxxRuntime.HashModel) (params : Params) (i_0 : Nat) (i_1 : Nat) (i_2 : Nat) (i_3 : Nat) (i_4 : Nat) (inputs : mxxMat1 × ByteArray × mxxMat1 × mxxMat1 × mxxMat1 × mxxMat1 × mxxMat1 × Unit) (outputs : mxxMat2 × mxxMat2 × Unit) : Prop :=
  let _params := params
  let _backend := backend
  let w_1_0 : mxxMat1 := inputs.1
  let w_3_0 : ByteArray := inputs.2.1
  let w_12_0 : mxxMat1 := inputs.2.2.1
  let w_13_0 : mxxMat1 := inputs.2.2.2.1
  let w_15_0 : mxxMat1 := inputs.2.2.2.2.1
  let w_23_0 : mxxMat1 := inputs.2.2.2.2.2.1
  let w_25_0 : mxxMat1 := inputs.2.2.2.2.2.2.1
  let w_0_0 : mxxMat2 := (MxxRuntime.unitRow ((Int.ofNat i_4)) : mxxMat2)
  let w_2_0 : Int := (Int.fdiv ((Int.ofNat i_4)) (25))
  ∃ (w_4_0 : mxxMat1),
    ∃ (w_5_0 : mxxMat3),
      ∃ (w_6_0 : mxxMat1),
        ∃ (w_7_0 : mxxMat3),
          ∃ (w_8_0 : mxxMat3),
            ∃ (w_9_0 : mxxMat4),
              ∃ (w_10_0 : mxxMat4),
                let w_11_0 : mxxMat3 := MxxRuntime.matrixMul w_1_0 w_10_0
                ∃ (w_14_0 : mxxMat3),
                  ∃ (w_16_0 : mxxMat3),
                    ∃ (w_17_0 : mxxMat3),
                      ∃ (w_18_0 : mxxMat4),
                        ∃ (w_19_0 : mxxMat4),
                          let w_20_0 : mxxMat3 := MxxRuntime.matrixMul w_12_0 w_19_0
                          let w_21_0 : mxxMat3 := MxxRuntime.matrixAdd w_11_0 w_20_0
                          ∃ (w_22_0 : mxxMat2),
                            let w_24_0 : mxxMat3 := MxxRuntime.matrixMul w_23_0 w_10_0
                            let w_26_0 : mxxMat3 := MxxRuntime.matrixMul w_25_0 w_19_0
                            let w_27_0 : mxxMat3 := MxxRuntime.matrixAdd w_24_0 w_26_0
                            ∃ (w_28_0 : mxxMat2),
                              scope_936.constraints_0 hashModel i_0 i_1 i_2 i_3 i_4 w_3_0 w_4_0 ∧
    scope_936.constraints_1 hashModel i_0 i_1 i_2 i_3 i_4 w_3_0 w_4_0 w_5_0 w_6_0 ∧
    scope_936.constraints_2 backend i_4 w_13_0 w_15_0 w_2_0 w_5_0 w_6_0 w_7_0 w_8_0 w_9_0 w_10_0 w_14_0 w_16_0 w_17_0 w_18_0 ∧
    scope_936.constraints_3 w_0_0 w_18_0 w_19_0 w_21_0 w_22_0 w_27_0 w_28_0 outputs

abbrev scope_1664.constraints_0 (w_1_0 : Fin 50 → mxxMat2) (w_8_0 : Fin 50 → mxxMat2) (w_4_0 : Int) (w_5_0 : mxxMat2) (w_6_0 : mxxMat2) (w_9_0 : mxxMat2) (w_10_0 : mxxMat2) (outputs : mxxMat2 × mxxMat2 × Unit) : Prop :=
  0 ≤ w_4_0 ∧
  w_4_0 < 50 ∧
  MxxRuntime.familyGetDynamic w_1_0 w_4_0 w_5_0 ∧
  0 ≤ w_4_0 ∧
  w_4_0 < 50 ∧
  MxxRuntime.familyGetDynamic w_8_0 w_4_0 w_9_0 ∧
  outputs = (w_6_0, (w_10_0, ()))

def scope_1664 (backend : MxxRuntime.BackendContext) (_ : MxxRuntime.HashModel) (params : Params) (_ : Nat) (_ : Nat) (_ : Nat) (_ : Nat) (i_4 : Nat) (inputs : mxxMat2 × mxxMat2 × (Fin 50 → mxxMat2) × (Fin 50 → mxxMat2) × Unit) (outputs : mxxMat2 × mxxMat2 × Unit) : Prop :=
  let _params := params
  let _backend := backend
  let w_0_0 : mxxMat2 := inputs.1
  let w_7_0 : mxxMat2 := inputs.2.1
  let w_1_0 : Fin 50 → mxxMat2 := inputs.2.2.1
  let w_8_0 : Fin 50 → mxxMat2 := inputs.2.2.2.1
  let w_2_0 : Int := (Int.ofNat i_4)
  let w_3_0 : Int := 2
  let w_4_0 : Int := (w_2_0 + w_3_0)
  ∃ (w_5_0 : mxxMat2),
    let w_6_0 : mxxMat2 := MxxRuntime.matrixAdd w_0_0 w_5_0
    ∃ (w_9_0 : mxxMat2),
      let w_10_0 : mxxMat2 := MxxRuntime.matrixAdd w_7_0 w_9_0
      scope_1664.constraints_0 w_1_0 w_8_0 w_4_0 w_5_0 w_6_0 w_9_0 w_10_0 outputs

abbrev scope_1553.InputType : Type :=
  mxxMat1 × mxxMat1 × mxxMat1 × mxxMat1 × ByteArray × (Fin 176000 → Int) × Int × mxxMat1 × mxxMat1 × mxxMat1 × mxxMat1 × ByteArray × (Fin 88000 → mxxMat1) × (Fin 88000 → mxxMat1) × Unit

set_option genInjectivity false in
set_option genSizeOf false in
structure scope_1553.Witness where
  w_6_0 : Int
  w_11_0 : Fin 50 → mxxMat2
  w_11_1 : Fin 50 → mxxMat2
  w_12_0 : mxxMat2
  w_13_0 : mxxMat2
  w_15_0 : mxxMat2
  w_16_0 : mxxMat2
  w_18_0 : mxxMat2
  w_18_1 : mxxMat2
  w_19_0 : mxxMat1
  w_21_0 : mxxMat1
  w_24_0 : mxxMat1
  w_26_0 : mxxMat1
  w_27_0 : mxxMat1
  w_28_0 : mxxMat1
  w_29_0 : Fin 50 → mxxMat2
  w_29_1 : Fin 50 → mxxMat2
  w_30_0 : mxxMat2
  w_31_0 : mxxMat2
  w_33_0 : mxxMat2
  w_34_0 : mxxMat2
  w_36_0 : mxxMat2
  w_36_1 : mxxMat2
  w_37_0 : mxxMat1
  w_40_0 : mxxMat1
  w_43_0 : mxxMat1
  w_46_0 : mxxMat1

abbrev scope_1553.constraints_3 (w_36_0 : mxxMat2) (w_36_1 : mxxMat2) (w_37_0 : mxxMat1) (w_38_0 : mxxMat1) (w_40_0 : mxxMat1) (w_41_0 : mxxMat1) (w_43_0 : mxxMat1) (w_44_0 : mxxMat1) (w_46_0 : mxxMat1) (w_47_0 : mxxMat1) (outputs : mxxMat1 × mxxMat1 × mxxMat1 × mxxMat1 × Unit) : Prop :=
  0 ≤ 0 ∧
  0 < 25 ∧
  25 ≤ 50 ∧
  MxxRuntime.sliceMatrix w_36_0 0 1 0 25 w_37_0 ∧
  0 ≤ 0 ∧
  0 < 1 ∧
  1 ≤ 1 ∧
  0 ≤ 25 ∧
  25 < 50 ∧
  50 ≤ 50 ∧
  MxxRuntime.sliceMatrix w_36_0 0 1 25 50 w_40_0 ∧
  0 ≤ 0 ∧
  0 < 1 ∧
  1 ≤ 1 ∧
  0 ≤ 0 ∧
  0 < 25 ∧
  25 ≤ 50 ∧
  MxxRuntime.sliceMatrix w_36_1 0 1 0 25 w_43_0 ∧
  0 ≤ 0 ∧
  0 < 1 ∧
  1 ≤ 1 ∧
  0 ≤ 25 ∧
  25 < 50 ∧
  50 ≤ 50 ∧
  MxxRuntime.sliceMatrix w_36_1 0 1 25 50 w_46_0 ∧
  outputs = (w_38_0, (w_41_0, (w_44_0, (w_47_0, ()))))

abbrev scope_1553.constraints_2 (backend : MxxRuntime.BackendContext) (hashModel : MxxRuntime.HashModel) (params : Params) (i_0 : Nat) (i_1 : Nat) (i_2 : Nat) (i_3 : Nat) (w_20_0 : ByteArray) (w_22_0 : Fin 88000 → mxxMat1) (w_25_0 : Fin 88000 → mxxMat1) (w_18_1 : mxxMat2) (w_19_0 : mxxMat1) (w_21_0 : mxxMat1) (w_23_0 : Int) (w_24_0 : mxxMat1) (w_26_0 : mxxMat1) (w_27_0 : mxxMat1) (w_28_0 : mxxMat1) (w_29_0 : Fin 50 → mxxMat2) (w_29_1 : Fin 50 → mxxMat2) (w_30_0 : mxxMat2) (w_31_0 : mxxMat2) (w_32_0 : mxxMat2) (w_33_0 : mxxMat2) (w_34_0 : mxxMat2) (w_35_0 : mxxMat2) (w_36_0 : mxxMat2) (w_36_1 : mxxMat2) : Prop :=
  (44000) ≠ 0 ∧
  0 ≤ w_23_0 ∧
  w_23_0 < 88000 ∧
  MxxRuntime.familyGetDynamic w_22_0 w_23_0 w_24_0 ∧
  0 ≤ w_23_0 ∧
  w_23_0 < 88000 ∧
  MxxRuntime.familyGetDynamic w_25_0 w_23_0 w_26_0 ∧
  0 ≤ 0 ∧
  0 < 1 ∧
  1 ≤ 1 ∧
  0 ≤ 0 ∧
  0 < 25 ∧
  25 ≤ 50 ∧
  MxxRuntime.sliceMatrix w_18_1 0 1 0 25 w_27_0 ∧
  0 ≤ 0 ∧
  0 < 1 ∧
  1 ≤ 1 ∧
  0 ≤ 25 ∧
  25 < 50 ∧
  50 ≤ 50 ∧
  MxxRuntime.sliceMatrix w_18_1 0 1 25 50 w_28_0 ∧
  (50) = 50 ∧
  (∀ i : Fin 50, scope_936 backend hashModel params i_0 i_1 i_2 i_3 i (w_19_0, (w_20_0, (w_21_0, (w_24_0, (w_26_0, (w_27_0, (w_28_0, ()))))))) ((w_29_0 i), ((w_29_1 i), ()))) ∧
  MxxRuntime.familyGetStatic w_29_0 (0) w_30_0 ∧
  MxxRuntime.familyGetStatic w_29_0 (1) w_31_0 ∧
  MxxRuntime.familyGetStatic w_29_1 (0) w_33_0 ∧
  MxxRuntime.familyGetStatic w_29_1 (1) w_34_0 ∧
  0 ≤ (48) ∧
  MxxIR.IterRuns (fun (i : Nat) (current next : mxxMat2 × mxxMat2 × Unit) => scope_1664 backend hashModel params i_0 i_1 i_2 i_3 i (current.1, (current.2.1, (w_29_0, (w_29_1, ())))) next) (Int.toNat (48)) (w_32_0, (w_35_0, ())) (w_36_0, (w_36_1, ())) ∧
  0 ≤ 0 ∧
  0 < 1 ∧
  1 ≤ 1

abbrev scope_1553.constraints_1 (w_18_0 : mxxMat2) (w_19_0 : mxxMat1) (w_21_0 : mxxMat1) : Prop :=
  0 < 1 ∧
  1 ≤ 1 ∧
  0 ≤ 0 ∧
  0 < 25 ∧
  25 ≤ 50 ∧
  MxxRuntime.sliceMatrix w_18_0 0 1 0 25 w_19_0 ∧
  0 ≤ 0 ∧
  0 < 1 ∧
  1 ≤ 1 ∧
  0 ≤ 25 ∧
  25 < 50 ∧
  50 ≤ 50 ∧
  MxxRuntime.sliceMatrix w_18_0 0 1 25 50 w_21_0 ∧
  (5500) ≠ 0 ∧
  (5500) ≠ 0 ∧
  (5) ≠ 0 ∧
  (25) ≠ 0 ∧
  (5500) ≠ 0 ∧
  (5) ≠ 0 ∧
  (5500) ≠ 0 ∧
  (5) ≠ 0 ∧
  (25) ≠ 0 ∧
  (44000) ≠ 0 ∧
  (5500) ≠ 0 ∧
  (5500) ≠ 0 ∧
  (5) ≠ 0 ∧
  (25) ≠ 0 ∧
  (5500) ≠ 0 ∧
  (5) ≠ 0 ∧
  (5500) ≠ 0 ∧
  (5) ≠ 0 ∧
  (25) ≠ 0

abbrev scope_1553.constraints_0 (backend : MxxRuntime.BackendContext) (hashModel : MxxRuntime.HashModel) (params : Params) (i_0 : Nat) (i_1 : Nat) (i_2 : Nat) (i_3 : Nat) (w_1_0 : ByteArray) (w_2_0 : Fin 176000 → Int) (w_7_0 : mxxMat1) (w_8_0 : mxxMat1) (w_9_0 : mxxMat1) (w_10_0 : mxxMat1) (w_5_0 : Int) (w_6_0 : Int) (w_11_0 : Fin 50 → mxxMat2) (w_11_1 : Fin 50 → mxxMat2) (w_12_0 : mxxMat2) (w_13_0 : mxxMat2) (w_14_0 : mxxMat2) (w_15_0 : mxxMat2) (w_16_0 : mxxMat2) (w_17_0 : mxxMat2) (w_18_0 : mxxMat2) (w_18_1 : mxxMat2) : Prop :=
  (5500) ≠ 0 ∧
  (5500) ≠ 0 ∧
  (5) ≠ 0 ∧
  (25) ≠ 0 ∧
  (5500) ≠ 0 ∧
  (5) ≠ 0 ∧
  (5500) ≠ 0 ∧
  (5) ≠ 0 ∧
  (25) ≠ 0 ∧
  (44000) ≠ 0 ∧
  (5500) ≠ 0 ∧
  (5500) ≠ 0 ∧
  (5) ≠ 0 ∧
  (25) ≠ 0 ∧
  (5500) ≠ 0 ∧
  (5) ≠ 0 ∧
  (5500) ≠ 0 ∧
  (5) ≠ 0 ∧
  (25) ≠ 0 ∧
  (44000) ≠ 0 ∧
  0 ≤ w_5_0 ∧
  w_5_0 < 176000 ∧
  MxxRuntime.familyGetDynamic w_2_0 w_5_0 w_6_0 ∧
  (50) = 50 ∧
  (∀ i : Fin 50, scope_935 backend hashModel params i_0 i_1 i_2 i_3 i (w_1_0, (w_6_0, (w_7_0, (w_8_0, (w_9_0, (w_10_0, ())))))) ((w_11_0 i), ((w_11_1 i), ()))) ∧
  MxxRuntime.familyGetStatic w_11_0 (0) w_12_0 ∧
  MxxRuntime.familyGetStatic w_11_0 (1) w_13_0 ∧
  MxxRuntime.familyGetStatic w_11_1 (0) w_15_0 ∧
  MxxRuntime.familyGetStatic w_11_1 (1) w_16_0 ∧
  0 ≤ (48) ∧
  MxxIR.IterRuns (fun (i : Nat) (current next : mxxMat2 × mxxMat2 × Unit) => scope_1663 backend hashModel params i_0 i_1 i_2 i_3 i (current.1, (current.2.1, (w_11_0, (w_11_1, ())))) next) (Int.toNat (48)) (w_14_0, (w_17_0, ())) (w_18_0, (w_18_1, ())) ∧
  0 ≤ 0

abbrev scope_1553.body (backend : MxxRuntime.BackendContext) (hashModel : MxxRuntime.HashModel) (params : Params) (i_0 : Nat) (i_1 : Nat) (i_2 : Nat) (i_3 : Nat) (inputs : (scope_1553.InputType)) (outputs : mxxMat1 × mxxMat1 × mxxMat1 × mxxMat1 × Unit) (witness : scope_1553.Witness) : Prop :=
  let _params := params
  let _backend := backend
  let w_0_0 : mxxMat1 := inputs.1
  let w_39_0 : mxxMat1 := inputs.2.1
  let w_42_0 : mxxMat1 := inputs.2.2.1
  let w_45_0 : mxxMat1 := inputs.2.2.2.1
  let w_1_0 : ByteArray := inputs.2.2.2.2.1
  let w_2_0 : Fin 176000 → Int := inputs.2.2.2.2.2.1
  let w_3_0 : Int := inputs.2.2.2.2.2.2.1
  let w_7_0 : mxxMat1 := inputs.2.2.2.2.2.2.2.1
  let w_8_0 : mxxMat1 := inputs.2.2.2.2.2.2.2.2.1
  let w_9_0 : mxxMat1 := inputs.2.2.2.2.2.2.2.2.2.1
  let w_10_0 : mxxMat1 := inputs.2.2.2.2.2.2.2.2.2.2.1
  let w_20_0 : ByteArray := inputs.2.2.2.2.2.2.2.2.2.2.2.1
  let w_22_0 : Fin 88000 → mxxMat1 := inputs.2.2.2.2.2.2.2.2.2.2.2.2.1
  let w_25_0 : Fin 88000 → mxxMat1 := inputs.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  let w_4_0 : Int := (((1 + (Int.ofNat i_3)) + (2 * (Int.fdiv ((((((1 + (Int.ofNat i_2)) + (5000 * (Int.fdiv (44000) (5500)))) + ((125 * (Int.fdiv (44000) (5500))) * (Int.fdiv ((Int.fdiv ((Int.ofNat i_1)) (5))) (25)))) + ((25 * (Int.fdiv (44000) (5500))) * (Int.fmod ((Int.ofNat i_1)) (5)))) + ((Int.fdiv (44000) (5500)) * (Int.fmod ((Int.fdiv ((Int.ofNat i_1)) (5))) (25))))) (44000)))) + (2 * (Int.fmod ((((((1 + (Int.ofNat i_2)) + (5000 * (Int.fdiv (44000) (5500)))) + ((125 * (Int.fdiv (44000) (5500))) * (Int.fdiv ((Int.fdiv ((Int.ofNat i_1)) (5))) (25)))) + ((25 * (Int.fdiv (44000) (5500))) * (Int.fmod ((Int.ofNat i_1)) (5)))) + ((Int.fdiv (44000) (5500)) * (Int.fmod ((Int.fdiv ((Int.ofNat i_1)) (5))) (25))))) (44000))))
  let w_5_0 : Int := (w_3_0 + w_4_0)
  let w_6_0 := witness.w_6_0
  let w_11_0 := witness.w_11_0
  let w_11_1 := witness.w_11_1
  let w_12_0 := witness.w_12_0
  let w_13_0 := witness.w_13_0
  let w_14_0 : mxxMat2 := MxxRuntime.matrixAdd w_12_0 w_13_0
  let w_15_0 := witness.w_15_0
  let w_16_0 := witness.w_16_0
  let w_17_0 : mxxMat2 := MxxRuntime.matrixAdd w_15_0 w_16_0
  let w_18_0 := witness.w_18_0
  let w_18_1 := witness.w_18_1
  let w_19_0 := witness.w_19_0
  let w_21_0 := witness.w_21_0
  let w_23_0 : Int := (((1 + (Int.ofNat i_3)) + (2 * (Int.fdiv ((((((1 + (Int.ofNat i_2)) + (5000 * (Int.fdiv (44000) (5500)))) + ((125 * (Int.fdiv (44000) (5500))) * (Int.fdiv ((Int.fdiv ((Int.ofNat i_1)) (5))) (25)))) + ((25 * (Int.fdiv (44000) (5500))) * (Int.fmod ((Int.ofNat i_1)) (5)))) + ((Int.fdiv (44000) (5500)) * (Int.fmod ((Int.fdiv ((Int.ofNat i_1)) (5))) (25))))) (44000)))) + (2 * (Int.fmod ((((((1 + (Int.ofNat i_2)) + (5000 * (Int.fdiv (44000) (5500)))) + ((125 * (Int.fdiv (44000) (5500))) * (Int.fdiv ((Int.fdiv ((Int.ofNat i_1)) (5))) (25)))) + ((25 * (Int.fdiv (44000) (5500))) * (Int.fmod ((Int.ofNat i_1)) (5)))) + ((Int.fdiv (44000) (5500)) * (Int.fmod ((Int.fdiv ((Int.ofNat i_1)) (5))) (25))))) (44000))))
  let w_24_0 := witness.w_24_0
  let w_26_0 := witness.w_26_0
  let w_27_0 := witness.w_27_0
  let w_28_0 := witness.w_28_0
  let w_29_0 := witness.w_29_0
  let w_29_1 := witness.w_29_1
  let w_30_0 := witness.w_30_0
  let w_31_0 := witness.w_31_0
  let w_32_0 : mxxMat2 := MxxRuntime.matrixAdd w_30_0 w_31_0
  let w_33_0 := witness.w_33_0
  let w_34_0 := witness.w_34_0
  let w_35_0 : mxxMat2 := MxxRuntime.matrixAdd w_33_0 w_34_0
  let w_36_0 := witness.w_36_0
  let w_36_1 := witness.w_36_1
  let w_37_0 := witness.w_37_0
  let w_38_0 : mxxMat1 := MxxRuntime.matrixAdd w_0_0 w_37_0
  let w_40_0 := witness.w_40_0
  let w_41_0 : mxxMat1 := MxxRuntime.matrixAdd w_39_0 w_40_0
  let w_43_0 := witness.w_43_0
  let w_44_0 : mxxMat1 := MxxRuntime.matrixAdd w_42_0 w_43_0
  let w_46_0 := witness.w_46_0
  let w_47_0 : mxxMat1 := MxxRuntime.matrixAdd w_45_0 w_46_0
  scope_1553.constraints_0 backend hashModel params i_0 i_1 i_2 i_3 w_1_0 w_2_0 w_7_0 w_8_0 w_9_0 w_10_0 w_5_0 w_6_0 w_11_0 w_11_1 w_12_0 w_13_0 w_14_0 w_15_0 w_16_0 w_17_0 w_18_0 w_18_1 ∧
    scope_1553.constraints_1 w_18_0 w_19_0 w_21_0 ∧
    scope_1553.constraints_2 backend hashModel params i_0 i_1 i_2 i_3 w_20_0 w_22_0 w_25_0 w_18_1 w_19_0 w_21_0 w_23_0 w_24_0 w_26_0 w_27_0 w_28_0 w_29_0 w_29_1 w_30_0 w_31_0 w_32_0 w_33_0 w_34_0 w_35_0 w_36_0 w_36_1 ∧
    scope_1553.constraints_3 w_36_0 w_36_1 w_37_0 w_38_0 w_40_0 w_41_0 w_43_0 w_44_0 w_46_0 w_47_0 outputs

def scope_1553 (backend : MxxRuntime.BackendContext) (hashModel : MxxRuntime.HashModel) (params : Params) (i_0 : Nat) (i_1 : Nat) (i_2 : Nat) (i_3 : Nat) (inputs : (scope_1553.InputType)) (outputs : mxxMat1 × mxxMat1 × mxxMat1 × mxxMat1 × Unit) : Prop :=
  ∃ witness : scope_1553.Witness,
    scope_1553.body backend hashModel params i_0 i_1 i_2 i_3 inputs outputs witness

abbrev scope_937.constraints_1 (backend : MxxRuntime.BackendContext) (i_4 : Nat) (w_12_0 : mxxMat1) (w_14_0 : mxxMat1) (w_0_0 : mxxMat2) (w_2_0 : Int) (w_13_0 : mxxMat3) (w_15_0 : mxxMat3) (w_16_0 : mxxMat3) (w_17_0 : mxxMat4) (w_18_0 : mxxMat4) (w_20_0 : mxxMat3) (w_21_0 : mxxMat2) (w_26_0 : mxxMat3) (w_27_0 : mxxMat2) (outputs : mxxMat2 × mxxMat2 × Unit) : Prop :=
  0 ≤ (Int.fmod ((Int.ofNat i_4)) (25)) ∧
  (Int.fmod ((Int.ofNat i_4)) (25)) < (1 + (Int.fmod ((Int.ofNat i_4)) (25))) ∧
  (1 + (Int.fmod ((Int.ofNat i_4)) (25))) ≤ 25 ∧
  MxxRuntime.sliceMatrix w_12_0 0 1 (Int.fmod ((Int.ofNat i_4)) (25)) (1 + (Int.fmod ((Int.ofNat i_4)) (25))) w_13_0 ∧
  0 ≤ 0 ∧
  0 < 1 ∧
  1 ≤ 1 ∧
  (25) ≠ 0 ∧
  (25) ≠ 0 ∧
  0 ≤ (Int.fmod ((Int.ofNat i_4)) (25)) ∧
  (Int.fmod ((Int.ofNat i_4)) (25)) < (1 + (Int.fmod ((Int.ofNat i_4)) (25))) ∧
  (1 + (Int.fmod ((Int.ofNat i_4)) (25))) ≤ 25 ∧
  MxxRuntime.sliceMatrix w_14_0 0 1 (Int.fmod ((Int.ofNat i_4)) (25)) (1 + (Int.fmod ((Int.ofNat i_4)) (25))) w_15_0 ∧
  0 ≤ w_2_0 ∧
  w_2_0 < 2 ∧
  2 = 2 ∧
  MxxRuntime.select w_2_0 [w_13_0, w_15_0] w_16_0 ∧
  MxxRuntime.gadgetDecomposeRuns backend 4096 25 w_16_0 w_17_0 ∧
  MxxRuntime.compactCenteredRebaseRuns 2048 w_17_0 w_18_0 ∧
  MxxRuntime.tensorRuns w_0_0 w_20_0 w_21_0 ∧
  MxxRuntime.tensorRuns w_0_0 w_26_0 w_27_0 ∧
  outputs = (w_21_0, (w_27_0, ()))

abbrev scope_937.constraints_0 (backend : MxxRuntime.BackendContext) (i_4 : Nat) (w_3_0 : mxxMat1) (w_5_0 : mxxMat1) (w_2_0 : Int) (w_4_0 : mxxMat3) (w_6_0 : mxxMat3) (w_7_0 : mxxMat3) (w_8_0 : mxxMat4) (w_9_0 : mxxMat4) : Prop :=
  0 ≤ ((Int.ofNat i_4)) ∧
  ((Int.ofNat i_4)) < 50 ∧
  (25) ≠ 0 ∧
  0 ≤ 0 ∧
  0 < 1 ∧
  1 ≤ 1 ∧
  (25) ≠ 0 ∧
  (25) ≠ 0 ∧
  0 ≤ (Int.fmod ((Int.ofNat i_4)) (25)) ∧
  (Int.fmod ((Int.ofNat i_4)) (25)) < (1 + (Int.fmod ((Int.ofNat i_4)) (25))) ∧
  (1 + (Int.fmod ((Int.ofNat i_4)) (25))) ≤ 25 ∧
  MxxRuntime.sliceMatrix w_3_0 0 1 (Int.fmod ((Int.ofNat i_4)) (25)) (1 + (Int.fmod ((Int.ofNat i_4)) (25))) w_4_0 ∧
  0 ≤ 0 ∧
  0 < 1 ∧
  1 ≤ 1 ∧
  (25) ≠ 0 ∧
  (25) ≠ 0 ∧
  0 ≤ (Int.fmod ((Int.ofNat i_4)) (25)) ∧
  (Int.fmod ((Int.ofNat i_4)) (25)) < (1 + (Int.fmod ((Int.ofNat i_4)) (25))) ∧
  (1 + (Int.fmod ((Int.ofNat i_4)) (25))) ≤ 25 ∧
  MxxRuntime.sliceMatrix w_5_0 0 1 (Int.fmod ((Int.ofNat i_4)) (25)) (1 + (Int.fmod ((Int.ofNat i_4)) (25))) w_6_0 ∧
  0 ≤ w_2_0 ∧
  w_2_0 < 2 ∧
  2 = 2 ∧
  MxxRuntime.select w_2_0 [w_4_0, w_6_0] w_7_0 ∧
  MxxRuntime.gadgetDecomposeRuns backend 4096 25 w_7_0 w_8_0 ∧
  MxxRuntime.compactCenteredRebaseRuns 2048 w_8_0 w_9_0 ∧
  0 ≤ 0 ∧
  0 < 1 ∧
  1 ≤ 1 ∧
  (25) ≠ 0 ∧
  (25) ≠ 0

def scope_937 (backend : MxxRuntime.BackendContext) (_ : MxxRuntime.HashModel) (params : Params) (_ : Nat) (_ : Nat) (_ : Nat) (_ : Nat) (i_4 : Nat) (inputs : mxxMat1 × mxxMat1 × mxxMat1 × mxxMat1 × mxxMat1 × mxxMat1 × mxxMat1 × mxxMat1 × Unit) (outputs : mxxMat2 × mxxMat2 × Unit) : Prop :=
  let _params := params
  let _backend := backend
  let w_1_0 : mxxMat1 := inputs.1
  let w_3_0 : mxxMat1 := inputs.2.1
  let w_5_0 : mxxMat1 := inputs.2.2.1
  let w_11_0 : mxxMat1 := inputs.2.2.2.1
  let w_12_0 : mxxMat1 := inputs.2.2.2.2.1
  let w_14_0 : mxxMat1 := inputs.2.2.2.2.2.1
  let w_22_0 : mxxMat1 := inputs.2.2.2.2.2.2.1
  let w_24_0 : mxxMat1 := inputs.2.2.2.2.2.2.2.1
  let w_0_0 : mxxMat2 := (MxxRuntime.unitRow ((Int.ofNat i_4)) : mxxMat2)
  let w_2_0 : Int := (Int.fdiv ((Int.ofNat i_4)) (25))
  ∃ (w_4_0 : mxxMat3),
    ∃ (w_6_0 : mxxMat3),
      ∃ (w_7_0 : mxxMat3),
        ∃ (w_8_0 : mxxMat4),
          ∃ (w_9_0 : mxxMat4),
            let w_10_0 : mxxMat3 := MxxRuntime.matrixMul w_1_0 w_9_0
            ∃ (w_13_0 : mxxMat3),
              ∃ (w_15_0 : mxxMat3),
                ∃ (w_16_0 : mxxMat3),
                  ∃ (w_17_0 : mxxMat4),
                    ∃ (w_18_0 : mxxMat4),
                      let w_19_0 : mxxMat3 := MxxRuntime.matrixMul w_11_0 w_18_0
                      let w_20_0 : mxxMat3 := MxxRuntime.matrixAdd w_10_0 w_19_0
                      ∃ (w_21_0 : mxxMat2),
                        let w_23_0 : mxxMat3 := MxxRuntime.matrixMul w_22_0 w_9_0
                        let w_25_0 : mxxMat3 := MxxRuntime.matrixMul w_24_0 w_18_0
                        let w_26_0 : mxxMat3 := MxxRuntime.matrixAdd w_23_0 w_25_0
                        ∃ (w_27_0 : mxxMat2),
                          scope_937.constraints_0 backend i_4 w_3_0 w_5_0 w_2_0 w_4_0 w_6_0 w_7_0 w_8_0 w_9_0 ∧
    scope_937.constraints_1 backend i_4 w_12_0 w_14_0 w_0_0 w_2_0 w_13_0 w_15_0 w_16_0 w_17_0 w_18_0 w_20_0 w_21_0 w_26_0 w_27_0 outputs

abbrev scope_1665.constraints_0 (w_1_0 : Fin 50 → mxxMat2) (w_8_0 : Fin 50 → mxxMat2) (w_4_0 : Int) (w_5_0 : mxxMat2) (w_6_0 : mxxMat2) (w_9_0 : mxxMat2) (w_10_0 : mxxMat2) (outputs : mxxMat2 × mxxMat2 × Unit) : Prop :=
  0 ≤ w_4_0 ∧
  w_4_0 < 50 ∧
  MxxRuntime.familyGetDynamic w_1_0 w_4_0 w_5_0 ∧
  0 ≤ w_4_0 ∧
  w_4_0 < 50 ∧
  MxxRuntime.familyGetDynamic w_8_0 w_4_0 w_9_0 ∧
  outputs = (w_6_0, (w_10_0, ()))

def scope_1665 (backend : MxxRuntime.BackendContext) (_ : MxxRuntime.HashModel) (params : Params) (_ : Nat) (_ : Nat) (_ : Nat) (_ : Nat) (i_4 : Nat) (inputs : mxxMat2 × mxxMat2 × (Fin 50 → mxxMat2) × (Fin 50 → mxxMat2) × Unit) (outputs : mxxMat2 × mxxMat2 × Unit) : Prop :=
  let _params := params
  let _backend := backend
  let w_0_0 : mxxMat2 := inputs.1
  let w_7_0 : mxxMat2 := inputs.2.1
  let w_1_0 : Fin 50 → mxxMat2 := inputs.2.2.1
  let w_8_0 : Fin 50 → mxxMat2 := inputs.2.2.2.1
  let w_2_0 : Int := (Int.ofNat i_4)
  let w_3_0 : Int := 2
  let w_4_0 : Int := (w_2_0 + w_3_0)
  ∃ (w_5_0 : mxxMat2),
    let w_6_0 : mxxMat2 := MxxRuntime.matrixAdd w_0_0 w_5_0
    ∃ (w_9_0 : mxxMat2),
      let w_10_0 : mxxMat2 := MxxRuntime.matrixAdd w_7_0 w_9_0
      scope_1665.constraints_0 w_1_0 w_8_0 w_4_0 w_5_0 w_6_0 w_9_0 w_10_0 outputs

abbrev scope_938.constraints_1 (backend : MxxRuntime.BackendContext) (hashModel : MxxRuntime.HashModel) (i_0 : Nat) (i_4 : Nat) (w_1_0 : ByteArray) (w_2_0 : Int) (w_14_0 : mxxMat1) (w_16_0 : mxxMat1) (w_0_0 : mxxMat2) (w_4_0 : Int) (w_15_0 : mxxMat3) (w_17_0 : mxxMat3) (w_18_0 : mxxMat3) (w_19_0 : mxxMat4) (w_20_0 : mxxMat4) (w_22_0 : mxxMat3) (w_23_0 : mxxMat2) (w_24_0 : mxxMat1) (w_26_0 : mxxMat1) (w_28_0 : mxxMat3) (w_29_0 : mxxMat2) (outputs : mxxMat2 × mxxMat2 × Unit) : Prop :=
  0 < 1 ∧
  1 ≤ 1 ∧
  (25) ≠ 0 ∧
  (25) ≠ 0 ∧
  0 ≤ (Int.fmod ((Int.ofNat i_4)) (25)) ∧
  (Int.fmod ((Int.ofNat i_4)) (25)) < (1 + (Int.fmod ((Int.ofNat i_4)) (25))) ∧
  (1 + (Int.fmod ((Int.ofNat i_4)) (25))) ≤ 25 ∧
  MxxRuntime.sliceMatrix w_14_0 0 1 (Int.fmod ((Int.ofNat i_4)) (25)) (1 + (Int.fmod ((Int.ofNat i_4)) (25))) w_15_0 ∧
  0 ≤ 0 ∧
  0 < 1 ∧
  1 ≤ 1 ∧
  (25) ≠ 0 ∧
  (25) ≠ 0 ∧
  0 ≤ (Int.fmod ((Int.ofNat i_4)) (25)) ∧
  (Int.fmod ((Int.ofNat i_4)) (25)) < (1 + (Int.fmod ((Int.ofNat i_4)) (25))) ∧
  (1 + (Int.fmod ((Int.ofNat i_4)) (25))) ≤ 25 ∧
  MxxRuntime.sliceMatrix w_16_0 0 1 (Int.fmod ((Int.ofNat i_4)) (25)) (1 + (Int.fmod ((Int.ofNat i_4)) (25))) w_17_0 ∧
  0 ≤ w_4_0 ∧
  w_4_0 < 2 ∧
  2 = 2 ∧
  MxxRuntime.select w_4_0 [w_15_0, w_17_0] w_18_0 ∧
  MxxRuntime.gadgetDecomposeRuns backend 4096 25 w_18_0 w_19_0 ∧
  MxxRuntime.compactCenteredRebaseRuns 2048 w_19_0 w_20_0 ∧
  MxxRuntime.tensorRuns w_0_0 w_22_0 w_23_0 ∧
  (2) ≠ 0 ∧
  MxxRuntime.hashSample (hashModel) ([114, 110, 115, 45, 98, 103, 103, 47, 114, 111, 111, 116, 45, 108, 117, 116, 45, 97]) ([.integer w_2_0, .bytes [100, 111, 109, 97, 105, 110], .u64Le ((Int.fdiv ((Int.ofNat i_0)) (2))), .bytes [99, 111, 109, 112, 111, 110, 101, 110, 116], .u64Le (2)]) (w_1_0) w_24_0 ∧
  (2) ≠ 0 ∧
  MxxRuntime.hashSample (hashModel) ([114, 110, 115, 45, 98, 103, 103, 47, 114, 111, 111, 116, 45, 108, 117, 116, 45, 97]) ([.integer w_2_0, .bytes [100, 111, 109, 97, 105, 110], .u64Le ((Int.fdiv ((Int.ofNat i_0)) (2))), .bytes [99, 111, 109, 112, 111, 110, 101, 110, 116], .u64Le (3)]) (w_1_0) w_26_0 ∧
  MxxRuntime.tensorRuns w_0_0 w_28_0 w_29_0 ∧
  outputs = (w_23_0, (w_29_0, ()))

abbrev scope_938.constraints_0 (backend : MxxRuntime.BackendContext) (hashModel : MxxRuntime.HashModel) (i_0 : Nat) (i_4 : Nat) (w_1_0 : ByteArray) (w_2_0 : Int) (w_5_0 : mxxMat1) (w_7_0 : mxxMat1) (w_3_0 : mxxMat1) (w_4_0 : Int) (w_6_0 : mxxMat3) (w_8_0 : mxxMat3) (w_9_0 : mxxMat3) (w_10_0 : mxxMat4) (w_11_0 : mxxMat4) (w_13_0 : mxxMat1) : Prop :=
  0 ≤ ((Int.ofNat i_4)) ∧
  ((Int.ofNat i_4)) < 50 ∧
  (2) ≠ 0 ∧
  MxxRuntime.hashSample (hashModel) ([114, 110, 115, 45, 98, 103, 103, 47, 114, 111, 111, 116, 45, 108, 117, 116, 45, 97]) ([.integer w_2_0, .bytes [100, 111, 109, 97, 105, 110], .u64Le ((Int.fdiv ((Int.ofNat i_0)) (2))), .bytes [99, 111, 109, 112, 111, 110, 101, 110, 116], .u64Le (0)]) (w_1_0) w_3_0 ∧
  (25) ≠ 0 ∧
  0 ≤ 0 ∧
  0 < 1 ∧
  1 ≤ 1 ∧
  (25) ≠ 0 ∧
  (25) ≠ 0 ∧
  0 ≤ (Int.fmod ((Int.ofNat i_4)) (25)) ∧
  (Int.fmod ((Int.ofNat i_4)) (25)) < (1 + (Int.fmod ((Int.ofNat i_4)) (25))) ∧
  (1 + (Int.fmod ((Int.ofNat i_4)) (25))) ≤ 25 ∧
  MxxRuntime.sliceMatrix w_5_0 0 1 (Int.fmod ((Int.ofNat i_4)) (25)) (1 + (Int.fmod ((Int.ofNat i_4)) (25))) w_6_0 ∧
  0 ≤ 0 ∧
  0 < 1 ∧
  1 ≤ 1 ∧
  (25) ≠ 0 ∧
  (25) ≠ 0 ∧
  0 ≤ (Int.fmod ((Int.ofNat i_4)) (25)) ∧
  (Int.fmod ((Int.ofNat i_4)) (25)) < (1 + (Int.fmod ((Int.ofNat i_4)) (25))) ∧
  (1 + (Int.fmod ((Int.ofNat i_4)) (25))) ≤ 25 ∧
  MxxRuntime.sliceMatrix w_7_0 0 1 (Int.fmod ((Int.ofNat i_4)) (25)) (1 + (Int.fmod ((Int.ofNat i_4)) (25))) w_8_0 ∧
  0 ≤ w_4_0 ∧
  w_4_0 < 2 ∧
  2 = 2 ∧
  MxxRuntime.select w_4_0 [w_6_0, w_8_0] w_9_0 ∧
  MxxRuntime.gadgetDecomposeRuns backend 4096 25 w_9_0 w_10_0 ∧
  MxxRuntime.compactCenteredRebaseRuns 2048 w_10_0 w_11_0 ∧
  (2) ≠ 0 ∧
  MxxRuntime.hashSample (hashModel) ([114, 110, 115, 45, 98, 103, 103, 47, 114, 111, 111, 116, 45, 108, 117, 116, 45, 97]) ([.integer w_2_0, .bytes [100, 111, 109, 97, 105, 110], .u64Le ((Int.fdiv ((Int.ofNat i_0)) (2))), .bytes [99, 111, 109, 112, 111, 110, 101, 110, 116], .u64Le (1)]) (w_1_0) w_13_0 ∧
  0 ≤ 0

def scope_938 (backend : MxxRuntime.BackendContext) (hashModel : MxxRuntime.HashModel) (params : Params) (i_0 : Nat) (_ : Nat) (_ : Nat) (_ : Nat) (i_4 : Nat) (inputs : ByteArray × Int × mxxMat1 × mxxMat1 × mxxMat1 × mxxMat1 × Unit) (outputs : mxxMat2 × mxxMat2 × Unit) : Prop :=
  let _params := params
  let _backend := backend
  let w_1_0 : ByteArray := inputs.1
  let w_2_0 : Int := inputs.2.1
  let w_5_0 : mxxMat1 := inputs.2.2.1
  let w_7_0 : mxxMat1 := inputs.2.2.2.1
  let w_14_0 : mxxMat1 := inputs.2.2.2.2.1
  let w_16_0 : mxxMat1 := inputs.2.2.2.2.2.1
  let w_0_0 : mxxMat2 := (MxxRuntime.unitRow ((Int.ofNat i_4)) : mxxMat2)
  ∃ (w_3_0 : mxxMat1),
    let w_4_0 : Int := (Int.fdiv ((Int.ofNat i_4)) (25))
    ∃ (w_6_0 : mxxMat3),
      ∃ (w_8_0 : mxxMat3),
        ∃ (w_9_0 : mxxMat3),
          ∃ (w_10_0 : mxxMat4),
            ∃ (w_11_0 : mxxMat4),
              let w_12_0 : mxxMat3 := MxxRuntime.matrixMul w_3_0 w_11_0
              ∃ (w_13_0 : mxxMat1),
                ∃ (w_15_0 : mxxMat3),
                  ∃ (w_17_0 : mxxMat3),
                    ∃ (w_18_0 : mxxMat3),
                      ∃ (w_19_0 : mxxMat4),
                        ∃ (w_20_0 : mxxMat4),
                          let w_21_0 : mxxMat3 := MxxRuntime.matrixMul w_13_0 w_20_0
                          let w_22_0 : mxxMat3 := MxxRuntime.matrixAdd w_12_0 w_21_0
                          ∃ (w_23_0 : mxxMat2),
                            ∃ (w_24_0 : mxxMat1),
                              let w_25_0 : mxxMat3 := MxxRuntime.matrixMul w_24_0 w_11_0
                              ∃ (w_26_0 : mxxMat1),
                                let w_27_0 : mxxMat3 := MxxRuntime.matrixMul w_26_0 w_20_0
                                let w_28_0 : mxxMat3 := MxxRuntime.matrixAdd w_25_0 w_27_0
                                ∃ (w_29_0 : mxxMat2),
                                  scope_938.constraints_0 backend hashModel i_0 i_4 w_1_0 w_2_0 w_5_0 w_7_0 w_3_0 w_4_0 w_6_0 w_8_0 w_9_0 w_10_0 w_11_0 w_13_0 ∧
    scope_938.constraints_1 backend hashModel i_0 i_4 w_1_0 w_2_0 w_14_0 w_16_0 w_0_0 w_4_0 w_15_0 w_17_0 w_18_0 w_19_0 w_20_0 w_22_0 w_23_0 w_24_0 w_26_0 w_28_0 w_29_0 outputs

abbrev scope_1666.constraints_0 (w_1_0 : Fin 50 → mxxMat2) (w_8_0 : Fin 50 → mxxMat2) (w_4_0 : Int) (w_5_0 : mxxMat2) (w_6_0 : mxxMat2) (w_9_0 : mxxMat2) (w_10_0 : mxxMat2) (outputs : mxxMat2 × mxxMat2 × Unit) : Prop :=
  0 ≤ w_4_0 ∧
  w_4_0 < 50 ∧
  MxxRuntime.familyGetDynamic w_1_0 w_4_0 w_5_0 ∧
  0 ≤ w_4_0 ∧
  w_4_0 < 50 ∧
  MxxRuntime.familyGetDynamic w_8_0 w_4_0 w_9_0 ∧
  outputs = (w_6_0, (w_10_0, ()))

def scope_1666 (backend : MxxRuntime.BackendContext) (_ : MxxRuntime.HashModel) (params : Params) (_ : Nat) (_ : Nat) (_ : Nat) (_ : Nat) (i_4 : Nat) (inputs : mxxMat2 × mxxMat2 × (Fin 50 → mxxMat2) × (Fin 50 → mxxMat2) × Unit) (outputs : mxxMat2 × mxxMat2 × Unit) : Prop :=
  let _params := params
  let _backend := backend
  let w_0_0 : mxxMat2 := inputs.1
  let w_7_0 : mxxMat2 := inputs.2.1
  let w_1_0 : Fin 50 → mxxMat2 := inputs.2.2.1
  let w_8_0 : Fin 50 → mxxMat2 := inputs.2.2.2.1
  let w_2_0 : Int := (Int.ofNat i_4)
  let w_3_0 : Int := 2
  let w_4_0 : Int := (w_2_0 + w_3_0)
  ∃ (w_5_0 : mxxMat2),
    let w_6_0 : mxxMat2 := MxxRuntime.matrixAdd w_0_0 w_5_0
    ∃ (w_9_0 : mxxMat2),
      let w_10_0 : mxxMat2 := MxxRuntime.matrixAdd w_7_0 w_9_0
      scope_1666.constraints_0 w_1_0 w_8_0 w_4_0 w_5_0 w_6_0 w_9_0 w_10_0 outputs

abbrev scope_1554.InputType : Type :=
  mxxMat1 × mxxMat1 × mxxMat1 × mxxMat1 × ByteArray × mxxMat1 × (Fin 8 → mxxMat1) × (Fin 8 → mxxMat1) × mxxMat1 × (Fin 8 → mxxMat1) × (Fin 8 → mxxMat1) × mxxMat1 × mxxMat1 × Unit

set_option genInjectivity false in
set_option genSizeOf false in
structure scope_1554.Witness where
  w_4_0 : mxxMat1
  w_7_0 : mxxMat1
  w_9_0 : mxxMat1
  w_11_0 : mxxMat1
  w_13_0 : mxxMat1
  w_15_0 : mxxMat1
  w_17_0 : mxxMat1
  w_19_0 : mxxMat1
  w_20_0 : Fin 50 → mxxMat2
  w_20_1 : Fin 50 → mxxMat2
  w_21_0 : mxxMat2
  w_22_0 : mxxMat2
  w_24_0 : mxxMat2
  w_25_0 : mxxMat2
  w_27_0 : mxxMat2
  w_27_1 : mxxMat2
  w_28_0 : mxxMat1
  w_29_0 : mxxMat1
  w_30_0 : mxxMat1
  w_31_0 : mxxMat1
  w_32_0 : Fin 50 → mxxMat2
  w_32_1 : Fin 50 → mxxMat2
  w_33_0 : mxxMat2
  w_34_0 : mxxMat2
  w_36_0 : mxxMat2
  w_37_0 : mxxMat2
  w_39_0 : mxxMat2
  w_39_1 : mxxMat2
  w_40_0 : mxxMat1
  w_43_0 : mxxMat1
  w_46_0 : mxxMat1
  w_49_0 : mxxMat1

abbrev scope_1554.constraints_3 (w_39_1 : mxxMat2) (w_41_0 : mxxMat1) (w_44_0 : mxxMat1) (w_47_0 : mxxMat1) (w_49_0 : mxxMat1) (w_50_0 : mxxMat1) (outputs : mxxMat1 × mxxMat1 × mxxMat1 × mxxMat1 × Unit) : Prop :=
  50 ≤ 50 ∧
  MxxRuntime.sliceMatrix w_39_1 0 1 25 50 w_49_0 ∧
  outputs = (w_41_0, (w_44_0, (w_47_0, (w_50_0, ()))))

abbrev scope_1554.constraints_2 (backend : MxxRuntime.BackendContext) (hashModel : MxxRuntime.HashModel) (params : Params) (i_0 : Nat) (i_1 : Nat) (i_2 : Nat) (i_3 : Nat) (w_32_0 : Fin 50 → mxxMat2) (w_32_1 : Fin 50 → mxxMat2) (w_33_0 : mxxMat2) (w_34_0 : mxxMat2) (w_35_0 : mxxMat2) (w_36_0 : mxxMat2) (w_37_0 : mxxMat2) (w_38_0 : mxxMat2) (w_39_0 : mxxMat2) (w_39_1 : mxxMat2) (w_40_0 : mxxMat1) (w_43_0 : mxxMat1) (w_46_0 : mxxMat1) : Prop :=
  MxxRuntime.familyGetStatic w_32_0 (0) w_33_0 ∧
  MxxRuntime.familyGetStatic w_32_0 (1) w_34_0 ∧
  MxxRuntime.familyGetStatic w_32_1 (0) w_36_0 ∧
  MxxRuntime.familyGetStatic w_32_1 (1) w_37_0 ∧
  0 ≤ (48) ∧
  MxxIR.IterRuns (fun (i : Nat) (current next : mxxMat2 × mxxMat2 × Unit) => scope_1666 backend hashModel params i_0 i_1 i_2 i_3 i (current.1, (current.2.1, (w_32_0, (w_32_1, ())))) next) (Int.toNat (48)) (w_35_0, (w_38_0, ())) (w_39_0, (w_39_1, ())) ∧
  0 ≤ 0 ∧
  0 < 1 ∧
  1 ≤ 1 ∧
  0 ≤ 0 ∧
  0 < 25 ∧
  25 ≤ 50 ∧
  MxxRuntime.sliceMatrix w_39_0 0 1 0 25 w_40_0 ∧
  0 ≤ 0 ∧
  0 < 1 ∧
  1 ≤ 1 ∧
  0 ≤ 25 ∧
  25 < 50 ∧
  50 ≤ 50 ∧
  MxxRuntime.sliceMatrix w_39_0 0 1 25 50 w_43_0 ∧
  0 ≤ 0 ∧
  0 < 1 ∧
  1 ≤ 1 ∧
  0 ≤ 0 ∧
  0 < 25 ∧
  25 ≤ 50 ∧
  MxxRuntime.sliceMatrix w_39_1 0 1 0 25 w_46_0 ∧
  0 ≤ 0 ∧
  0 < 1 ∧
  1 ≤ 1 ∧
  0 ≤ 25 ∧
  25 < 50

abbrev scope_1554.constraints_1 (backend : MxxRuntime.BackendContext) (hashModel : MxxRuntime.HashModel) (params : Params) (i_0 : Nat) (i_1 : Nat) (i_2 : Nat) (i_3 : Nat) (w_1_0 : ByteArray) (w_2_0 : Int) (w_20_0 : Fin 50 → mxxMat2) (w_20_1 : Fin 50 → mxxMat2) (w_23_0 : mxxMat2) (w_26_0 : mxxMat2) (w_27_0 : mxxMat2) (w_27_1 : mxxMat2) (w_28_0 : mxxMat1) (w_29_0 : mxxMat1) (w_30_0 : mxxMat1) (w_31_0 : mxxMat1) (w_32_0 : Fin 50 → mxxMat2) (w_32_1 : Fin 50 → mxxMat2) : Prop :=
  0 ≤ (48) ∧
  MxxIR.IterRuns (fun (i : Nat) (current next : mxxMat2 × mxxMat2 × Unit) => scope_1665 backend hashModel params i_0 i_1 i_2 i_3 i (current.1, (current.2.1, (w_20_0, (w_20_1, ())))) next) (Int.toNat (48)) (w_23_0, (w_26_0, ())) (w_27_0, (w_27_1, ())) ∧
  0 ≤ 0 ∧
  0 < 1 ∧
  1 ≤ 1 ∧
  0 ≤ 0 ∧
  0 < 25 ∧
  25 ≤ 50 ∧
  MxxRuntime.sliceMatrix w_27_0 0 1 0 25 w_28_0 ∧
  0 ≤ 0 ∧
  0 < 1 ∧
  1 ≤ 1 ∧
  0 ≤ 25 ∧
  25 < 50 ∧
  50 ≤ 50 ∧
  MxxRuntime.sliceMatrix w_27_0 0 1 25 50 w_29_0 ∧
  0 ≤ 0 ∧
  0 < 1 ∧
  1 ≤ 1 ∧
  0 ≤ 0 ∧
  0 < 25 ∧
  25 ≤ 50 ∧
  MxxRuntime.sliceMatrix w_27_1 0 1 0 25 w_30_0 ∧
  0 ≤ 0 ∧
  0 < 1 ∧
  1 ≤ 1 ∧
  0 ≤ 25 ∧
  25 < 50 ∧
  50 ≤ 50 ∧
  MxxRuntime.sliceMatrix w_27_1 0 1 25 50 w_31_0 ∧
  (50) = 50 ∧
  (∀ i : Fin 50, scope_938 backend hashModel params i_0 i_1 i_2 i_3 i (w_1_0, (w_2_0, (w_28_0, (w_29_0, (w_30_0, (w_31_0, ())))))) ((w_32_0 i), ((w_32_1 i), ())))

abbrev scope_1554.constraints_0 (backend : MxxRuntime.BackendContext) (hashModel : MxxRuntime.HashModel) (params : Params) (i_0 : Nat) (i_1 : Nat) (i_2 : Nat) (i_3 : Nat) (w_3_0 : mxxMat1) (w_5_0 : Fin 8 → mxxMat1) (w_8_0 : Fin 8 → mxxMat1) (w_10_0 : mxxMat1) (w_12_0 : Fin 8 → mxxMat1) (w_14_0 : Fin 8 → mxxMat1) (w_16_0 : mxxMat1) (w_18_0 : mxxMat1) (w_4_0 : mxxMat1) (w_6_0 : Int) (w_7_0 : mxxMat1) (w_9_0 : mxxMat1) (w_11_0 : mxxMat1) (w_13_0 : mxxMat1) (w_15_0 : mxxMat1) (w_17_0 : mxxMat1) (w_19_0 : mxxMat1) (w_20_0 : Fin 50 → mxxMat2) (w_20_1 : Fin 50 → mxxMat2) (w_21_0 : mxxMat2) (w_22_0 : mxxMat2) (w_24_0 : mxxMat2) (w_25_0 : mxxMat2) : Prop :=
  0 ≤ ((Int.ofNat i_3)) ∧
  ((Int.ofNat i_3)) < 8 ∧
  0 ≤ ((Int.ofNat i_3)) ∧
  ((Int.ofNat i_3)) < 8 ∧
  MxxRuntime.ringAutomorphismRuns ((MxxIR.selectInt ((Int.ofNat i_3)) [(1), (3), (5), (7), (9), (11), (13), (15)])) w_3_0 w_4_0 ∧
  0 ≤ w_6_0 ∧
  w_6_0 < 8 ∧
  MxxRuntime.familyGetDynamic w_5_0 w_6_0 w_7_0 ∧
  0 ≤ w_6_0 ∧
  w_6_0 < 8 ∧
  MxxRuntime.familyGetDynamic w_8_0 w_6_0 w_9_0 ∧
  0 ≤ ((Int.ofNat i_3)) ∧
  ((Int.ofNat i_3)) < 8 ∧
  MxxRuntime.ringAutomorphismRuns ((MxxIR.selectInt ((Int.ofNat i_3)) [(1), (3), (5), (7), (9), (11), (13), (15)])) w_10_0 w_11_0 ∧
  0 ≤ w_6_0 ∧
  w_6_0 < 8 ∧
  MxxRuntime.familyGetDynamic w_12_0 w_6_0 w_13_0 ∧
  0 ≤ w_6_0 ∧
  w_6_0 < 8 ∧
  MxxRuntime.familyGetDynamic w_14_0 w_6_0 w_15_0 ∧
  0 ≤ ((Int.ofNat i_3)) ∧
  ((Int.ofNat i_3)) < 8 ∧
  MxxRuntime.ringAutomorphismRuns ((MxxIR.selectInt ((Int.ofNat i_3)) [(1), (3), (5), (7), (9), (11), (13), (15)])) w_16_0 w_17_0 ∧
  0 ≤ ((Int.ofNat i_3)) ∧
  ((Int.ofNat i_3)) < 8 ∧
  MxxRuntime.ringAutomorphismRuns ((MxxIR.selectInt ((Int.ofNat i_3)) [(1), (3), (5), (7), (9), (11), (13), (15)])) w_18_0 w_19_0 ∧
  (50) = 50 ∧
  (∀ i : Fin 50, scope_937 backend hashModel params i_0 i_1 i_2 i_3 i (w_4_0, (w_7_0, (w_9_0, (w_11_0, (w_13_0, (w_15_0, (w_17_0, (w_19_0, ())))))))) ((w_20_0 i), ((w_20_1 i), ()))) ∧
  MxxRuntime.familyGetStatic w_20_0 (0) w_21_0 ∧
  MxxRuntime.familyGetStatic w_20_0 (1) w_22_0 ∧
  MxxRuntime.familyGetStatic w_20_1 (0) w_24_0 ∧
  MxxRuntime.familyGetStatic w_20_1 (1) w_25_0

abbrev scope_1554.body (backend : MxxRuntime.BackendContext) (hashModel : MxxRuntime.HashModel) (params : Params) (i_0 : Nat) (i_1 : Nat) (i_2 : Nat) (i_3 : Nat) (inputs : (scope_1554.InputType)) (outputs : mxxMat1 × mxxMat1 × mxxMat1 × mxxMat1 × Unit) (witness : scope_1554.Witness) : Prop :=
  let _params := params
  let _backend := backend
  let w_0_0 : mxxMat1 := inputs.1
  let w_42_0 : mxxMat1 := inputs.2.1
  let w_45_0 : mxxMat1 := inputs.2.2.1
  let w_48_0 : mxxMat1 := inputs.2.2.2.1
  let w_1_0 : ByteArray := inputs.2.2.2.2.1
  let w_3_0 : mxxMat1 := inputs.2.2.2.2.2.1
  let w_5_0 : Fin 8 → mxxMat1 := inputs.2.2.2.2.2.2.1
  let w_8_0 : Fin 8 → mxxMat1 := inputs.2.2.2.2.2.2.2.1
  let w_10_0 : mxxMat1 := inputs.2.2.2.2.2.2.2.2.1
  let w_12_0 : Fin 8 → mxxMat1 := inputs.2.2.2.2.2.2.2.2.2.1
  let w_14_0 : Fin 8 → mxxMat1 := inputs.2.2.2.2.2.2.2.2.2.2.1
  let w_16_0 : mxxMat1 := inputs.2.2.2.2.2.2.2.2.2.2.2.1
  let w_18_0 : mxxMat1 := inputs.2.2.2.2.2.2.2.2.2.2.2.2.1
  let w_2_0 : Int := (MxxIR.selectInt ((Int.ofNat i_3)) [(1), (3), (5), (7), (9), (11), (13), (15)])
  let w_4_0 := witness.w_4_0
  let w_6_0 : Int := (Int.ofNat i_3)
  let w_7_0 := witness.w_7_0
  let w_9_0 := witness.w_9_0
  let w_11_0 := witness.w_11_0
  let w_13_0 := witness.w_13_0
  let w_15_0 := witness.w_15_0
  let w_17_0 := witness.w_17_0
  let w_19_0 := witness.w_19_0
  let w_20_0 := witness.w_20_0
  let w_20_1 := witness.w_20_1
  let w_21_0 := witness.w_21_0
  let w_22_0 := witness.w_22_0
  let w_23_0 : mxxMat2 := MxxRuntime.matrixAdd w_21_0 w_22_0
  let w_24_0 := witness.w_24_0
  let w_25_0 := witness.w_25_0
  let w_26_0 : mxxMat2 := MxxRuntime.matrixAdd w_24_0 w_25_0
  let w_27_0 := witness.w_27_0
  let w_27_1 := witness.w_27_1
  let w_28_0 := witness.w_28_0
  let w_29_0 := witness.w_29_0
  let w_30_0 := witness.w_30_0
  let w_31_0 := witness.w_31_0
  let w_32_0 := witness.w_32_0
  let w_32_1 := witness.w_32_1
  let w_33_0 := witness.w_33_0
  let w_34_0 := witness.w_34_0
  let w_35_0 : mxxMat2 := MxxRuntime.matrixAdd w_33_0 w_34_0
  let w_36_0 := witness.w_36_0
  let w_37_0 := witness.w_37_0
  let w_38_0 : mxxMat2 := MxxRuntime.matrixAdd w_36_0 w_37_0
  let w_39_0 := witness.w_39_0
  let w_39_1 := witness.w_39_1
  let w_40_0 := witness.w_40_0
  let w_41_0 : mxxMat1 := MxxRuntime.matrixAdd w_0_0 w_40_0
  let w_43_0 := witness.w_43_0
  let w_44_0 : mxxMat1 := MxxRuntime.matrixAdd w_42_0 w_43_0
  let w_46_0 := witness.w_46_0
  let w_47_0 : mxxMat1 := MxxRuntime.matrixAdd w_45_0 w_46_0
  let w_49_0 := witness.w_49_0
  let w_50_0 : mxxMat1 := MxxRuntime.matrixAdd w_48_0 w_49_0
  scope_1554.constraints_0 backend hashModel params i_0 i_1 i_2 i_3 w_3_0 w_5_0 w_8_0 w_10_0 w_12_0 w_14_0 w_16_0 w_18_0 w_4_0 w_6_0 w_7_0 w_9_0 w_11_0 w_13_0 w_15_0 w_17_0 w_19_0 w_20_0 w_20_1 w_21_0 w_22_0 w_24_0 w_25_0 ∧
    scope_1554.constraints_1 backend hashModel params i_0 i_1 i_2 i_3 w_1_0 w_2_0 w_20_0 w_20_1 w_23_0 w_26_0 w_27_0 w_27_1 w_28_0 w_29_0 w_30_0 w_31_0 w_32_0 w_32_1 ∧
    scope_1554.constraints_2 backend hashModel params i_0 i_1 i_2 i_3 w_32_0 w_32_1 w_33_0 w_34_0 w_35_0 w_36_0 w_37_0 w_38_0 w_39_0 w_39_1 w_40_0 w_43_0 w_46_0 ∧
    scope_1554.constraints_3 w_39_1 w_41_0 w_44_0 w_47_0 w_49_0 w_50_0 outputs

def scope_1554 (backend : MxxRuntime.BackendContext) (hashModel : MxxRuntime.HashModel) (params : Params) (i_0 : Nat) (i_1 : Nat) (i_2 : Nat) (i_3 : Nat) (inputs : (scope_1554.InputType)) (outputs : mxxMat1 × mxxMat1 × mxxMat1 × mxxMat1 × Unit) : Prop :=
  ∃ witness : scope_1554.Witness,
    scope_1554.body backend hashModel params i_0 i_1 i_2 i_3 inputs outputs witness

abbrev scope_1316.InputType : Type :=
  mxxMat1 × mxxMat1 × mxxMat1 × mxxMat1 × ByteArray × (Fin 176000 → Int) × Int × (Fin 176000 → Int) × Int × ByteArray × (Fin 88000 → mxxMat1) × (Fin 88000 → mxxMat1) × (Fin 88000 → mxxMat1) × (Fin 88000 → mxxMat1) × (Fin 8 → mxxMat1) × (Fin 8 → mxxMat1) × (Fin 8 → mxxMat1) × (Fin 8 → mxxMat1) × Unit

set_option genInjectivity false in
set_option genSizeOf false in
structure scope_1316.Witness where
  w_7_0 : Int
  w_12_0 : Int
  w_13_0 : Fin 50 → mxxMat2
  w_13_1 : Fin 50 → mxxMat2
  w_14_0 : mxxMat2
  w_15_0 : mxxMat2
  w_17_0 : mxxMat2
  w_18_0 : mxxMat2
  w_20_0 : mxxMat2
  w_20_1 : mxxMat2
  w_21_0 : mxxMat1
  w_23_0 : mxxMat1
  w_26_0 : mxxMat1
  w_28_0 : mxxMat1
  w_29_0 : mxxMat1
  w_30_0 : mxxMat1
  w_31_0 : Fin 50 → mxxMat2
  w_31_1 : Fin 50 → mxxMat2
  w_32_0 : mxxMat2
  w_33_0 : mxxMat2
  w_35_0 : mxxMat2
  w_36_0 : mxxMat2
  w_38_0 : mxxMat2
  w_38_1 : mxxMat2
  w_39_0 : mxxMat1
  w_40_0 : mxxMat1
  w_41_0 : mxxMat1
  w_42_0 : mxxMat1
  w_43_0 : mxxMat1
  w_43_1 : mxxMat1
  w_43_2 : mxxMat1
  w_43_3 : mxxMat1
  w_44_0 : Fin 50 → mxxMat2
  w_44_1 : Fin 50 → mxxMat2
  w_45_0 : mxxMat2
  w_46_0 : mxxMat2
  w_48_0 : mxxMat2
  w_49_0 : mxxMat2
  w_51_0 : mxxMat2
  w_51_1 : mxxMat2
  w_52_0 : mxxMat1
  w_53_0 : mxxMat1
  w_56_0 : mxxMat1
  w_58_0 : mxxMat1
  w_59_0 : mxxMat1
  w_60_0 : mxxMat1
  w_61_0 : Fin 50 → mxxMat2
  w_61_1 : Fin 50 → mxxMat2
  w_62_0 : mxxMat2
  w_63_0 : mxxMat2
  w_65_0 : mxxMat2
  w_66_0 : mxxMat2
  w_68_0 : mxxMat2
  w_68_1 : mxxMat2
  w_69_0 : mxxMat1
  w_70_0 : mxxMat1
  w_71_0 : mxxMat1
  w_72_0 : mxxMat1
  w_73_0 : mxxMat1
  w_73_1 : mxxMat1
  w_73_2 : mxxMat1
  w_73_3 : mxxMat1
  w_78_0 : mxxMat1
  w_78_1 : mxxMat1
  w_78_2 : mxxMat1
  w_78_3 : mxxMat1

abbrev scope_1316.constraints_8 (w_81_0 : mxxMat1) (w_85_0 : mxxMat1) (w_89_0 : mxxMat1) (w_93_0 : mxxMat1) (outputs : mxxMat1 × mxxMat1 × mxxMat1 × mxxMat1 × Unit) : Prop :=
  (25) ≠ 0 ∧
  (8) ≠ 0 ∧
  (5500) ≠ 0 ∧
  (5500) ≠ 0 ∧
  (5) ≠ 0 ∧
  (25) ≠ 0 ∧
  (5500) ≠ 0 ∧
  (5) ≠ 0 ∧
  (5500) ≠ 0 ∧
  (5) ≠ 0 ∧
  (25) ≠ 0 ∧
  (8) ≠ 0 ∧
  (5500) ≠ 0 ∧
  (5500) ≠ 0 ∧
  (5) ≠ 0 ∧
  (25) ≠ 0 ∧
  (5500) ≠ 0 ∧
  (5) ≠ 0 ∧
  (5500) ≠ 0 ∧
  (5) ≠ 0 ∧
  (25) ≠ 0 ∧
  (8) ≠ 0 ∧
  (5500) ≠ 0 ∧
  (5500) ≠ 0 ∧
  (5) ≠ 0 ∧
  (25) ≠ 0 ∧
  (5500) ≠ 0 ∧
  (5) ≠ 0 ∧
  (5500) ≠ 0 ∧
  (5) ≠ 0 ∧
  (25) ≠ 0 ∧
  (8) ≠ 0 ∧
  outputs = (w_81_0, (w_85_0, (w_89_0, (w_93_0, ()))))

abbrev scope_1316.constraints_7 (backend : MxxRuntime.BackendContext) (hashModel : MxxRuntime.HashModel) (params : Params) (i_0 : Nat) (i_1 : Nat) (i_2 : Nat) (w_2_0 : ByteArray) (w_3_0 : Fin 176000 → Int) (w_4_0 : Int) (w_22_0 : ByteArray) (w_54_0 : Fin 88000 → mxxMat1) (w_57_0 : Fin 88000 → mxxMat1) (w_74_0 : Fin 8 → mxxMat1) (w_75_0 : Fin 8 → mxxMat1) (w_76_0 : Fin 8 → mxxMat1) (w_77_0 : Fin 8 → mxxMat1) (w_1_0 : mxxMat1) (w_43_0 : mxxMat1) (w_43_1 : mxxMat1) (w_43_2 : mxxMat1) (w_43_3 : mxxMat1) (w_68_0 : mxxMat2) (w_68_1 : mxxMat2) (w_69_0 : mxxMat1) (w_70_0 : mxxMat1) (w_71_0 : mxxMat1) (w_72_0 : mxxMat1) (w_73_0 : mxxMat1) (w_73_1 : mxxMat1) (w_73_2 : mxxMat1) (w_73_3 : mxxMat1) (w_78_0 : mxxMat1) (w_78_1 : mxxMat1) (w_78_2 : mxxMat1) (w_78_3 : mxxMat1) : Prop :=
  0 < 1 ∧
  1 ≤ 1 ∧
  0 ≤ 25 ∧
  25 < 50 ∧
  50 ≤ 50 ∧
  MxxRuntime.sliceMatrix w_68_0 0 1 25 50 w_70_0 ∧
  0 ≤ 0 ∧
  0 < 1 ∧
  1 ≤ 1 ∧
  0 ≤ 0 ∧
  0 < 25 ∧
  25 ≤ 50 ∧
  MxxRuntime.sliceMatrix w_68_1 0 1 0 25 w_71_0 ∧
  0 ≤ 0 ∧
  0 < 1 ∧
  1 ≤ 1 ∧
  0 ≤ 25 ∧
  25 < 50 ∧
  50 ≤ 50 ∧
  MxxRuntime.sliceMatrix w_68_1 0 1 25 50 w_72_0 ∧
  0 ≤ (1) ∧
  MxxIR.IterRuns (fun (i : Nat) (current next : mxxMat1 × mxxMat1 × mxxMat1 × mxxMat1 × Unit) => scope_1553 backend hashModel params i_0 i_1 i_2 i (current.1, (current.2.1, (current.2.2.1, (current.2.2.2.1, (w_2_0, (w_3_0, (w_4_0, (w_43_0, (w_43_1, (w_43_2, (w_43_3, (w_22_0, (w_54_0, (w_57_0, ())))))))))))))) next) (Int.toNat (1)) (w_69_0, (w_70_0, (w_71_0, (w_72_0, ())))) (w_73_0, (w_73_1, (w_73_2, (w_73_3, ())))) ∧
  0 ≤ (8) ∧
  MxxIR.IterRuns (fun (i : Nat) (current next : mxxMat1 × mxxMat1 × mxxMat1 × mxxMat1 × Unit) => scope_1554 backend hashModel params i_0 i_1 i_2 i (current.1, (current.2.1, (current.2.2.1, (current.2.2.2.1, (w_2_0, (w_73_0, (w_74_0, (w_75_0, (w_73_1, (w_76_0, (w_77_0, (w_73_2, (w_73_3, ()))))))))))))) next) (Int.toNat (8)) (w_1_0, (w_1_0, (w_1_0, (w_1_0, ())))) (w_78_0, (w_78_1, (w_78_2, (w_78_3, ())))) ∧
  (5500) ≠ 0 ∧
  (5500) ≠ 0 ∧
  (5) ≠ 0 ∧
  (25) ≠ 0 ∧
  (5500) ≠ 0 ∧
  (5) ≠ 0 ∧
  (5500) ≠ 0 ∧
  (5) ≠ 0

abbrev scope_1316.constraints_6 (backend : MxxRuntime.BackendContext) (hashModel : MxxRuntime.HashModel) (params : Params) (i_0 : Nat) (i_1 : Nat) (i_2 : Nat) (w_22_0 : ByteArray) (w_57_0 : Fin 88000 → mxxMat1) (w_51_1 : mxxMat2) (w_52_0 : mxxMat1) (w_53_0 : mxxMat1) (w_55_0 : Int) (w_56_0 : mxxMat1) (w_58_0 : mxxMat1) (w_59_0 : mxxMat1) (w_60_0 : mxxMat1) (w_61_0 : Fin 50 → mxxMat2) (w_61_1 : Fin 50 → mxxMat2) (w_62_0 : mxxMat2) (w_63_0 : mxxMat2) (w_64_0 : mxxMat2) (w_65_0 : mxxMat2) (w_66_0 : mxxMat2) (w_67_0 : mxxMat2) (w_68_0 : mxxMat2) (w_68_1 : mxxMat2) (w_69_0 : mxxMat1) : Prop :=
  w_55_0 < 88000 ∧
  MxxRuntime.familyGetDynamic w_57_0 w_55_0 w_58_0 ∧
  0 ≤ 0 ∧
  0 < 1 ∧
  1 ≤ 1 ∧
  0 ≤ 0 ∧
  0 < 25 ∧
  25 ≤ 50 ∧
  MxxRuntime.sliceMatrix w_51_1 0 1 0 25 w_59_0 ∧
  0 ≤ 0 ∧
  0 < 1 ∧
  1 ≤ 1 ∧
  0 ≤ 25 ∧
  25 < 50 ∧
  50 ≤ 50 ∧
  MxxRuntime.sliceMatrix w_51_1 0 1 25 50 w_60_0 ∧
  (50) = 50 ∧
  (∀ i : Fin 50, scope_826 backend hashModel params i_0 i_1 i_2 i (w_52_0, (w_22_0, (w_53_0, (w_56_0, (w_58_0, (w_59_0, (w_60_0, ()))))))) ((w_61_0 i), ((w_61_1 i), ()))) ∧
  MxxRuntime.familyGetStatic w_61_0 (0) w_62_0 ∧
  MxxRuntime.familyGetStatic w_61_0 (1) w_63_0 ∧
  MxxRuntime.familyGetStatic w_61_1 (0) w_65_0 ∧
  MxxRuntime.familyGetStatic w_61_1 (1) w_66_0 ∧
  0 ≤ (48) ∧
  MxxIR.IterRuns (fun (i : Nat) (current next : mxxMat2 × mxxMat2 × Unit) => scope_1552 backend hashModel params i_0 i_1 i_2 i (current.1, (current.2.1, (w_61_0, (w_61_1, ())))) next) (Int.toNat (48)) (w_64_0, (w_67_0, ())) (w_68_0, (w_68_1, ())) ∧
  0 ≤ 0 ∧
  0 < 1 ∧
  1 ≤ 1 ∧
  0 ≤ 0 ∧
  0 < 25 ∧
  25 ≤ 50 ∧
  MxxRuntime.sliceMatrix w_68_0 0 1 0 25 w_69_0 ∧
  0 ≤ 0

abbrev scope_1316.constraints_5 (w_54_0 : Fin 88000 → mxxMat1) (w_51_0 : mxxMat2) (w_52_0 : mxxMat1) (w_53_0 : mxxMat1) (w_55_0 : Int) (w_56_0 : mxxMat1) : Prop :=
  MxxRuntime.sliceMatrix w_51_0 0 1 0 25 w_52_0 ∧
  0 ≤ 0 ∧
  0 < 1 ∧
  1 ≤ 1 ∧
  0 ≤ 25 ∧
  25 < 50 ∧
  50 ≤ 50 ∧
  MxxRuntime.sliceMatrix w_51_0 0 1 25 50 w_53_0 ∧
  (5500) ≠ 0 ∧
  (5500) ≠ 0 ∧
  (5) ≠ 0 ∧
  (25) ≠ 0 ∧
  (5500) ≠ 0 ∧
  (5) ≠ 0 ∧
  (5500) ≠ 0 ∧
  (5) ≠ 0 ∧
  (25) ≠ 0 ∧
  (44000) ≠ 0 ∧
  (5500) ≠ 0 ∧
  (5500) ≠ 0 ∧
  (5) ≠ 0 ∧
  (25) ≠ 0 ∧
  (5500) ≠ 0 ∧
  (5) ≠ 0 ∧
  (5500) ≠ 0 ∧
  (5) ≠ 0 ∧
  (25) ≠ 0 ∧
  (44000) ≠ 0 ∧
  0 ≤ w_55_0 ∧
  w_55_0 < 88000 ∧
  MxxRuntime.familyGetDynamic w_54_0 w_55_0 w_56_0 ∧
  0 ≤ w_55_0

abbrev scope_1316.constraints_4 (backend : MxxRuntime.BackendContext) (hashModel : MxxRuntime.HashModel) (params : Params) (i_0 : Nat) (i_1 : Nat) (i_2 : Nat) (w_2_0 : ByteArray) (w_8_0 : Fin 176000 → Int) (w_9_0 : Int) (w_22_0 : ByteArray) (w_24_0 : Fin 88000 → mxxMat1) (w_27_0 : Fin 88000 → mxxMat1) (w_7_0 : Int) (w_38_0 : mxxMat2) (w_38_1 : mxxMat2) (w_39_0 : mxxMat1) (w_40_0 : mxxMat1) (w_41_0 : mxxMat1) (w_42_0 : mxxMat1) (w_43_0 : mxxMat1) (w_43_1 : mxxMat1) (w_43_2 : mxxMat1) (w_43_3 : mxxMat1) (w_44_0 : Fin 50 → mxxMat2) (w_44_1 : Fin 50 → mxxMat2) (w_45_0 : mxxMat2) (w_46_0 : mxxMat2) (w_47_0 : mxxMat2) (w_48_0 : mxxMat2) (w_49_0 : mxxMat2) (w_50_0 : mxxMat2) (w_51_0 : mxxMat2) (w_51_1 : mxxMat2) : Prop :=
  50 ≤ 50 ∧
  MxxRuntime.sliceMatrix w_38_0 0 1 25 50 w_40_0 ∧
  0 ≤ 0 ∧
  0 < 1 ∧
  1 ≤ 1 ∧
  0 ≤ 0 ∧
  0 < 25 ∧
  25 ≤ 50 ∧
  MxxRuntime.sliceMatrix w_38_1 0 1 0 25 w_41_0 ∧
  0 ≤ 0 ∧
  0 < 1 ∧
  1 ≤ 1 ∧
  0 ≤ 25 ∧
  25 < 50 ∧
  50 ≤ 50 ∧
  MxxRuntime.sliceMatrix w_38_1 0 1 25 50 w_42_0 ∧
  0 ≤ (1) ∧
  MxxIR.IterRuns (fun (i : Nat) (current next : mxxMat1 × mxxMat1 × mxxMat1 × mxxMat1 × Unit) => scope_1550 backend hashModel params i_0 i_1 i_2 i (current.1, (current.2.1, (current.2.2.1, (current.2.2.2.1, (w_2_0, (w_8_0, (w_9_0, (w_22_0, (w_24_0, (w_27_0, ())))))))))) next) (Int.toNat (1)) (w_39_0, (w_40_0, (w_41_0, (w_42_0, ())))) (w_43_0, (w_43_1, (w_43_2, (w_43_3, ())))) ∧
  (50) = 50 ∧
  (∀ i : Fin 50, scope_825 backend hashModel params i_0 i_1 i_2 i (w_2_0, (w_7_0, (w_43_0, (w_43_1, (w_43_2, (w_43_3, ())))))) ((w_44_0 i), ((w_44_1 i), ()))) ∧
  MxxRuntime.familyGetStatic w_44_0 (0) w_45_0 ∧
  MxxRuntime.familyGetStatic w_44_0 (1) w_46_0 ∧
  MxxRuntime.familyGetStatic w_44_1 (0) w_48_0 ∧
  MxxRuntime.familyGetStatic w_44_1 (1) w_49_0 ∧
  0 ≤ (48) ∧
  MxxIR.IterRuns (fun (i : Nat) (current next : mxxMat2 × mxxMat2 × Unit) => scope_1551 backend hashModel params i_0 i_1 i_2 i (current.1, (current.2.1, (w_44_0, (w_44_1, ())))) next) (Int.toNat (48)) (w_47_0, (w_50_0, ())) (w_51_0, (w_51_1, ())) ∧
  0 ≤ 0 ∧
  0 < 1 ∧
  1 ≤ 1 ∧
  0 ≤ 0 ∧
  0 < 25 ∧
  25 ≤ 50

abbrev scope_1316.constraints_3 (backend : MxxRuntime.BackendContext) (hashModel : MxxRuntime.HashModel) (params : Params) (i_0 : Nat) (i_1 : Nat) (i_2 : Nat) (w_22_0 : ByteArray) (w_20_1 : mxxMat2) (w_21_0 : mxxMat1) (w_23_0 : mxxMat1) (w_26_0 : mxxMat1) (w_28_0 : mxxMat1) (w_29_0 : mxxMat1) (w_30_0 : mxxMat1) (w_31_0 : Fin 50 → mxxMat2) (w_31_1 : Fin 50 → mxxMat2) (w_32_0 : mxxMat2) (w_33_0 : mxxMat2) (w_34_0 : mxxMat2) (w_35_0 : mxxMat2) (w_36_0 : mxxMat2) (w_37_0 : mxxMat2) (w_38_0 : mxxMat2) (w_38_1 : mxxMat2) (w_39_0 : mxxMat1) : Prop :=
  1 ≤ 1 ∧
  0 ≤ 0 ∧
  0 < 25 ∧
  25 ≤ 50 ∧
  MxxRuntime.sliceMatrix w_20_1 0 1 0 25 w_29_0 ∧
  0 ≤ 0 ∧
  0 < 1 ∧
  1 ≤ 1 ∧
  0 ≤ 25 ∧
  25 < 50 ∧
  50 ≤ 50 ∧
  MxxRuntime.sliceMatrix w_20_1 0 1 25 50 w_30_0 ∧
  (50) = 50 ∧
  (∀ i : Fin 50, scope_824 backend hashModel params i_0 i_1 i_2 i (w_21_0, (w_22_0, (w_23_0, (w_26_0, (w_28_0, (w_29_0, (w_30_0, ()))))))) ((w_31_0 i), ((w_31_1 i), ()))) ∧
  MxxRuntime.familyGetStatic w_31_0 (0) w_32_0 ∧
  MxxRuntime.familyGetStatic w_31_0 (1) w_33_0 ∧
  MxxRuntime.familyGetStatic w_31_1 (0) w_35_0 ∧
  MxxRuntime.familyGetStatic w_31_1 (1) w_36_0 ∧
  0 ≤ (48) ∧
  MxxIR.IterRuns (fun (i : Nat) (current next : mxxMat2 × mxxMat2 × Unit) => scope_1549 backend hashModel params i_0 i_1 i_2 i (current.1, (current.2.1, (w_31_0, (w_31_1, ())))) next) (Int.toNat (48)) (w_34_0, (w_37_0, ())) (w_38_0, (w_38_1, ())) ∧
  0 ≤ 0 ∧
  0 < 1 ∧
  1 ≤ 1 ∧
  0 ≤ 0 ∧
  0 < 25 ∧
  25 ≤ 50 ∧
  MxxRuntime.sliceMatrix w_38_0 0 1 0 25 w_39_0 ∧
  0 ≤ 0 ∧
  0 < 1 ∧
  1 ≤ 1 ∧
  0 ≤ 25 ∧
  25 < 50

abbrev scope_1316.constraints_2 (w_24_0 : Fin 88000 → mxxMat1) (w_27_0 : Fin 88000 → mxxMat1) (w_20_0 : mxxMat2) (w_23_0 : mxxMat1) (w_25_0 : Int) (w_26_0 : mxxMat1) (w_28_0 : mxxMat1) : Prop :=
  0 ≤ 25 ∧
  25 < 50 ∧
  50 ≤ 50 ∧
  MxxRuntime.sliceMatrix w_20_0 0 1 25 50 w_23_0 ∧
  (5500) ≠ 0 ∧
  (5500) ≠ 0 ∧
  (5) ≠ 0 ∧
  (25) ≠ 0 ∧
  (5500) ≠ 0 ∧
  (5) ≠ 0 ∧
  (5500) ≠ 0 ∧
  (5) ≠ 0 ∧
  (25) ≠ 0 ∧
  (44000) ≠ 0 ∧
  (5500) ≠ 0 ∧
  (5500) ≠ 0 ∧
  (5) ≠ 0 ∧
  (25) ≠ 0 ∧
  (5500) ≠ 0 ∧
  (5) ≠ 0 ∧
  (5500) ≠ 0 ∧
  (5) ≠ 0 ∧
  (25) ≠ 0 ∧
  (44000) ≠ 0 ∧
  0 ≤ w_25_0 ∧
  w_25_0 < 88000 ∧
  MxxRuntime.familyGetDynamic w_24_0 w_25_0 w_26_0 ∧
  0 ≤ w_25_0 ∧
  w_25_0 < 88000 ∧
  MxxRuntime.familyGetDynamic w_27_0 w_25_0 w_28_0 ∧
  0 ≤ 0 ∧
  0 < 1

abbrev scope_1316.constraints_1 (backend : MxxRuntime.BackendContext) (hashModel : MxxRuntime.HashModel) (params : Params) (i_0 : Nat) (i_1 : Nat) (i_2 : Nat) (w_2_0 : ByteArray) (w_8_0 : Fin 176000 → Int) (w_11_0 : Int) (w_12_0 : Int) (w_13_0 : Fin 50 → mxxMat2) (w_13_1 : Fin 50 → mxxMat2) (w_14_0 : mxxMat2) (w_15_0 : mxxMat2) (w_16_0 : mxxMat2) (w_17_0 : mxxMat2) (w_18_0 : mxxMat2) (w_19_0 : mxxMat2) (w_20_0 : mxxMat2) (w_20_1 : mxxMat2) (w_21_0 : mxxMat1) : Prop :=
  (44000) ≠ 0 ∧
  (5500) ≠ 0 ∧
  (5500) ≠ 0 ∧
  (5) ≠ 0 ∧
  (25) ≠ 0 ∧
  (5500) ≠ 0 ∧
  (5) ≠ 0 ∧
  (5500) ≠ 0 ∧
  (5) ≠ 0 ∧
  (25) ≠ 0 ∧
  (44000) ≠ 0 ∧
  0 ≤ w_11_0 ∧
  w_11_0 < 176000 ∧
  MxxRuntime.familyGetDynamic w_8_0 w_11_0 w_12_0 ∧
  (50) = 50 ∧
  (∀ i : Fin 50, scope_823 backend hashModel params i_0 i_1 i_2 i (w_2_0, (w_12_0, ())) ((w_13_0 i), ((w_13_1 i), ()))) ∧
  MxxRuntime.familyGetStatic w_13_0 (0) w_14_0 ∧
  MxxRuntime.familyGetStatic w_13_0 (1) w_15_0 ∧
  MxxRuntime.familyGetStatic w_13_1 (0) w_17_0 ∧
  MxxRuntime.familyGetStatic w_13_1 (1) w_18_0 ∧
  0 ≤ (48) ∧
  MxxIR.IterRuns (fun (i : Nat) (current next : mxxMat2 × mxxMat2 × Unit) => scope_1548 backend hashModel params i_0 i_1 i_2 i (current.1, (current.2.1, (w_13_0, (w_13_1, ())))) next) (Int.toNat (48)) (w_16_0, (w_19_0, ())) (w_20_0, (w_20_1, ())) ∧
  0 ≤ 0 ∧
  0 < 1 ∧
  1 ≤ 1 ∧
  0 ≤ 0 ∧
  0 < 25 ∧
  25 ≤ 50 ∧
  MxxRuntime.sliceMatrix w_20_0 0 1 0 25 w_21_0 ∧
  0 ≤ 0 ∧
  0 < 1 ∧
  1 ≤ 1

abbrev scope_1316.constraints_0 (w_3_0 : Fin 176000 → Int) (w_6_0 : Int) (w_7_0 : Int) : Prop :=
  (5500) ≠ 0 ∧
  (5500) ≠ 0 ∧
  (5) ≠ 0 ∧
  (25) ≠ 0 ∧
  (5500) ≠ 0 ∧
  (5) ≠ 0 ∧
  (5500) ≠ 0 ∧
  (5) ≠ 0 ∧
  (25) ≠ 0 ∧
  (44000) ≠ 0 ∧
  (5500) ≠ 0 ∧
  (5500) ≠ 0 ∧
  (5) ≠ 0 ∧
  (25) ≠ 0 ∧
  (5500) ≠ 0 ∧
  (5) ≠ 0 ∧
  (5500) ≠ 0 ∧
  (5) ≠ 0 ∧
  (25) ≠ 0 ∧
  (44000) ≠ 0 ∧
  0 ≤ w_6_0 ∧
  w_6_0 < 176000 ∧
  MxxRuntime.familyGetDynamic w_3_0 w_6_0 w_7_0 ∧
  (5500) ≠ 0 ∧
  (5500) ≠ 0 ∧
  (5) ≠ 0 ∧
  (25) ≠ 0 ∧
  (5500) ≠ 0 ∧
  (5) ≠ 0 ∧
  (5500) ≠ 0 ∧
  (5) ≠ 0 ∧
  (25) ≠ 0

abbrev scope_1316.body (backend : MxxRuntime.BackendContext) (hashModel : MxxRuntime.HashModel) (params : Params) (i_0 : Nat) (i_1 : Nat) (i_2 : Nat) (inputs : (scope_1316.InputType)) (outputs : mxxMat1 × mxxMat1 × mxxMat1 × mxxMat1 × Unit) (witness : scope_1316.Witness) : Prop :=
  let _params := params
  let _backend := backend
  let w_0_0 : mxxMat1 := inputs.1
  let w_82_0 : mxxMat1 := inputs.2.1
  let w_86_0 : mxxMat1 := inputs.2.2.1
  let w_90_0 : mxxMat1 := inputs.2.2.2.1
  let w_2_0 : ByteArray := inputs.2.2.2.2.1
  let w_3_0 : Fin 176000 → Int := inputs.2.2.2.2.2.1
  let w_4_0 : Int := inputs.2.2.2.2.2.2.1
  let w_8_0 : Fin 176000 → Int := inputs.2.2.2.2.2.2.2.1
  let w_9_0 : Int := inputs.2.2.2.2.2.2.2.2.1
  let w_22_0 : ByteArray := inputs.2.2.2.2.2.2.2.2.2.1
  let w_24_0 : Fin 88000 → mxxMat1 := inputs.2.2.2.2.2.2.2.2.2.2.1
  let w_27_0 : Fin 88000 → mxxMat1 := inputs.2.2.2.2.2.2.2.2.2.2.2.1
  let w_54_0 : Fin 88000 → mxxMat1 := inputs.2.2.2.2.2.2.2.2.2.2.2.2.1
  let w_57_0 : Fin 88000 → mxxMat1 := inputs.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  let w_74_0 : Fin 8 → mxxMat1 := inputs.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  let w_75_0 : Fin 8 → mxxMat1 := inputs.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  let w_76_0 : Fin 8 → mxxMat1 := inputs.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  let w_77_0 : Fin 8 → mxxMat1 := inputs.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  let w_1_0 : mxxMat1 := (0 : mxxMat1)
  let w_5_0 : Int := ((2 * (Int.fdiv ((((((1 + (Int.ofNat i_2)) + (5000 * (Int.fdiv (44000) (5500)))) + ((125 * (Int.fdiv (44000) (5500))) * (Int.fdiv ((Int.fdiv ((Int.ofNat i_1)) (5))) (25)))) + ((25 * (Int.fdiv (44000) (5500))) * (Int.fmod ((Int.ofNat i_1)) (5)))) + ((Int.fdiv (44000) (5500)) * (Int.fmod ((Int.fdiv ((Int.ofNat i_1)) (5))) (25))))) (44000))) + (2 * (Int.fmod ((((((1 + (Int.ofNat i_2)) + (5000 * (Int.fdiv (44000) (5500)))) + ((125 * (Int.fdiv (44000) (5500))) * (Int.fdiv ((Int.fdiv ((Int.ofNat i_1)) (5))) (25)))) + ((25 * (Int.fdiv (44000) (5500))) * (Int.fmod ((Int.ofNat i_1)) (5)))) + ((Int.fdiv (44000) (5500)) * (Int.fmod ((Int.fdiv ((Int.ofNat i_1)) (5))) (25))))) (44000))))
  let w_6_0 : Int := (w_4_0 + w_5_0)
  let w_7_0 := witness.w_7_0
  let w_10_0 : Int := ((2 * (Int.fdiv ((((((1 + (Int.ofNat i_2)) + (5000 * (Int.fdiv (44000) (5500)))) + ((125 * (Int.fdiv (44000) (5500))) * (Int.fdiv ((Int.fdiv ((Int.ofNat i_1)) (5))) (25)))) + ((25 * (Int.fdiv (44000) (5500))) * (Int.fmod ((Int.ofNat i_1)) (5)))) + ((Int.fdiv (44000) (5500)) * (Int.fmod ((Int.fdiv ((Int.ofNat i_1)) (5))) (25))))) (44000))) + (2 * (Int.fmod ((((((1 + (Int.ofNat i_2)) + (5000 * (Int.fdiv (44000) (5500)))) + ((125 * (Int.fdiv (44000) (5500))) * (Int.fdiv ((Int.fdiv ((Int.ofNat i_1)) (5))) (25)))) + ((25 * (Int.fdiv (44000) (5500))) * (Int.fmod ((Int.ofNat i_1)) (5)))) + ((Int.fdiv (44000) (5500)) * (Int.fmod ((Int.fdiv ((Int.ofNat i_1)) (5))) (25))))) (44000))))
  let w_11_0 : Int := (w_9_0 + w_10_0)
  let w_12_0 := witness.w_12_0
  let w_13_0 := witness.w_13_0
  let w_13_1 := witness.w_13_1
  let w_14_0 := witness.w_14_0
  let w_15_0 := witness.w_15_0
  let w_16_0 : mxxMat2 := MxxRuntime.matrixAdd w_14_0 w_15_0
  let w_17_0 := witness.w_17_0
  let w_18_0 := witness.w_18_0
  let w_19_0 : mxxMat2 := MxxRuntime.matrixAdd w_17_0 w_18_0
  let w_20_0 := witness.w_20_0
  let w_20_1 := witness.w_20_1
  let w_21_0 := witness.w_21_0
  let w_23_0 := witness.w_23_0
  let w_25_0 : Int := ((2 * (Int.fdiv ((((((1 + (Int.ofNat i_2)) + (5000 * (Int.fdiv (44000) (5500)))) + ((125 * (Int.fdiv (44000) (5500))) * (Int.fdiv ((Int.fdiv ((Int.ofNat i_1)) (5))) (25)))) + ((25 * (Int.fdiv (44000) (5500))) * (Int.fmod ((Int.ofNat i_1)) (5)))) + ((Int.fdiv (44000) (5500)) * (Int.fmod ((Int.fdiv ((Int.ofNat i_1)) (5))) (25))))) (44000))) + (2 * (Int.fmod ((((((1 + (Int.ofNat i_2)) + (5000 * (Int.fdiv (44000) (5500)))) + ((125 * (Int.fdiv (44000) (5500))) * (Int.fdiv ((Int.fdiv ((Int.ofNat i_1)) (5))) (25)))) + ((25 * (Int.fdiv (44000) (5500))) * (Int.fmod ((Int.ofNat i_1)) (5)))) + ((Int.fdiv (44000) (5500)) * (Int.fmod ((Int.fdiv ((Int.ofNat i_1)) (5))) (25))))) (44000))))
  let w_26_0 := witness.w_26_0
  let w_28_0 := witness.w_28_0
  let w_29_0 := witness.w_29_0
  let w_30_0 := witness.w_30_0
  let w_31_0 := witness.w_31_0
  let w_31_1 := witness.w_31_1
  let w_32_0 := witness.w_32_0
  let w_33_0 := witness.w_33_0
  let w_34_0 : mxxMat2 := MxxRuntime.matrixAdd w_32_0 w_33_0
  let w_35_0 := witness.w_35_0
  let w_36_0 := witness.w_36_0
  let w_37_0 : mxxMat2 := MxxRuntime.matrixAdd w_35_0 w_36_0
  let w_38_0 := witness.w_38_0
  let w_38_1 := witness.w_38_1
  let w_39_0 := witness.w_39_0
  let w_40_0 := witness.w_40_0
  let w_41_0 := witness.w_41_0
  let w_42_0 := witness.w_42_0
  let w_43_0 := witness.w_43_0
  let w_43_1 := witness.w_43_1
  let w_43_2 := witness.w_43_2
  let w_43_3 := witness.w_43_3
  let w_44_0 := witness.w_44_0
  let w_44_1 := witness.w_44_1
  let w_45_0 := witness.w_45_0
  let w_46_0 := witness.w_46_0
  let w_47_0 : mxxMat2 := MxxRuntime.matrixAdd w_45_0 w_46_0
  let w_48_0 := witness.w_48_0
  let w_49_0 := witness.w_49_0
  let w_50_0 : mxxMat2 := MxxRuntime.matrixAdd w_48_0 w_49_0
  let w_51_0 := witness.w_51_0
  let w_51_1 := witness.w_51_1
  let w_52_0 := witness.w_52_0
  let w_53_0 := witness.w_53_0
  let w_55_0 : Int := ((2 * (Int.fdiv ((((((1 + (Int.ofNat i_2)) + (5000 * (Int.fdiv (44000) (5500)))) + ((125 * (Int.fdiv (44000) (5500))) * (Int.fdiv ((Int.fdiv ((Int.ofNat i_1)) (5))) (25)))) + ((25 * (Int.fdiv (44000) (5500))) * (Int.fmod ((Int.ofNat i_1)) (5)))) + ((Int.fdiv (44000) (5500)) * (Int.fmod ((Int.fdiv ((Int.ofNat i_1)) (5))) (25))))) (44000))) + (2 * (Int.fmod ((((((1 + (Int.ofNat i_2)) + (5000 * (Int.fdiv (44000) (5500)))) + ((125 * (Int.fdiv (44000) (5500))) * (Int.fdiv ((Int.fdiv ((Int.ofNat i_1)) (5))) (25)))) + ((25 * (Int.fdiv (44000) (5500))) * (Int.fmod ((Int.ofNat i_1)) (5)))) + ((Int.fdiv (44000) (5500)) * (Int.fmod ((Int.fdiv ((Int.ofNat i_1)) (5))) (25))))) (44000))))
  let w_56_0 := witness.w_56_0
  let w_58_0 := witness.w_58_0
  let w_59_0 := witness.w_59_0
  let w_60_0 := witness.w_60_0
  let w_61_0 := witness.w_61_0
  let w_61_1 := witness.w_61_1
  let w_62_0 := witness.w_62_0
  let w_63_0 := witness.w_63_0
  let w_64_0 : mxxMat2 := MxxRuntime.matrixAdd w_62_0 w_63_0
  let w_65_0 := witness.w_65_0
  let w_66_0 := witness.w_66_0
  let w_67_0 : mxxMat2 := MxxRuntime.matrixAdd w_65_0 w_66_0
  let w_68_0 := witness.w_68_0
  let w_68_1 := witness.w_68_1
  let w_69_0 := witness.w_69_0
  let w_70_0 := witness.w_70_0
  let w_71_0 := witness.w_71_0
  let w_72_0 := witness.w_72_0
  let w_73_0 := witness.w_73_0
  let w_73_1 := witness.w_73_1
  let w_73_2 := witness.w_73_2
  let w_73_3 := witness.w_73_3
  let w_78_0 := witness.w_78_0
  let w_78_1 := witness.w_78_1
  let w_78_2 := witness.w_78_2
  let w_78_3 := witness.w_78_3
  let w_79_0 : Int := (Int.fmod ((((((1 + (Int.ofNat i_2)) + (5000 * (Int.fdiv (44000) (5500)))) + ((125 * (Int.fdiv (44000) (5500))) * (Int.fdiv ((Int.fdiv ((Int.ofNat i_1)) (5))) (25)))) + ((25 * (Int.fdiv (44000) (5500))) * (Int.fmod ((Int.ofNat i_1)) (5)))) + ((Int.fdiv (44000) (5500)) * (Int.fmod ((Int.fdiv ((Int.ofNat i_1)) (5))) (25))))) (8))
  let w_80_0 : mxxMat1 := MxxRuntime.multiplyMonomial w_78_0 w_79_0
  let w_81_0 : mxxMat1 := MxxRuntime.matrixAdd w_0_0 w_80_0
  let w_83_0 : Int := (Int.fmod ((((((1 + (Int.ofNat i_2)) + (5000 * (Int.fdiv (44000) (5500)))) + ((125 * (Int.fdiv (44000) (5500))) * (Int.fdiv ((Int.fdiv ((Int.ofNat i_1)) (5))) (25)))) + ((25 * (Int.fdiv (44000) (5500))) * (Int.fmod ((Int.ofNat i_1)) (5)))) + ((Int.fdiv (44000) (5500)) * (Int.fmod ((Int.fdiv ((Int.ofNat i_1)) (5))) (25))))) (8))
  let w_84_0 : mxxMat1 := MxxRuntime.multiplyMonomial w_78_1 w_83_0
  let w_85_0 : mxxMat1 := MxxRuntime.matrixAdd w_82_0 w_84_0
  let w_87_0 : Int := (Int.fmod ((((((1 + (Int.ofNat i_2)) + (5000 * (Int.fdiv (44000) (5500)))) + ((125 * (Int.fdiv (44000) (5500))) * (Int.fdiv ((Int.fdiv ((Int.ofNat i_1)) (5))) (25)))) + ((25 * (Int.fdiv (44000) (5500))) * (Int.fmod ((Int.ofNat i_1)) (5)))) + ((Int.fdiv (44000) (5500)) * (Int.fmod ((Int.fdiv ((Int.ofNat i_1)) (5))) (25))))) (8))
  let w_88_0 : mxxMat1 := MxxRuntime.multiplyMonomial w_78_2 w_87_0
  let w_89_0 : mxxMat1 := MxxRuntime.matrixAdd w_86_0 w_88_0
  let w_91_0 : Int := (Int.fmod ((((((1 + (Int.ofNat i_2)) + (5000 * (Int.fdiv (44000) (5500)))) + ((125 * (Int.fdiv (44000) (5500))) * (Int.fdiv ((Int.fdiv ((Int.ofNat i_1)) (5))) (25)))) + ((25 * (Int.fdiv (44000) (5500))) * (Int.fmod ((Int.ofNat i_1)) (5)))) + ((Int.fdiv (44000) (5500)) * (Int.fmod ((Int.fdiv ((Int.ofNat i_1)) (5))) (25))))) (8))
  let w_92_0 : mxxMat1 := MxxRuntime.multiplyMonomial w_78_3 w_91_0
  let w_93_0 : mxxMat1 := MxxRuntime.matrixAdd w_90_0 w_92_0
  scope_1316.constraints_0 w_3_0 w_6_0 w_7_0 ∧
    scope_1316.constraints_1 backend hashModel params i_0 i_1 i_2 w_2_0 w_8_0 w_11_0 w_12_0 w_13_0 w_13_1 w_14_0 w_15_0 w_16_0 w_17_0 w_18_0 w_19_0 w_20_0 w_20_1 w_21_0 ∧
    scope_1316.constraints_2 w_24_0 w_27_0 w_20_0 w_23_0 w_25_0 w_26_0 w_28_0 ∧
    scope_1316.constraints_3 backend hashModel params i_0 i_1 i_2 w_22_0 w_20_1 w_21_0 w_23_0 w_26_0 w_28_0 w_29_0 w_30_0 w_31_0 w_31_1 w_32_0 w_33_0 w_34_0 w_35_0 w_36_0 w_37_0 w_38_0 w_38_1 w_39_0 ∧
    scope_1316.constraints_4 backend hashModel params i_0 i_1 i_2 w_2_0 w_8_0 w_9_0 w_22_0 w_24_0 w_27_0 w_7_0 w_38_0 w_38_1 w_39_0 w_40_0 w_41_0 w_42_0 w_43_0 w_43_1 w_43_2 w_43_3 w_44_0 w_44_1 w_45_0 w_46_0 w_47_0 w_48_0 w_49_0 w_50_0 w_51_0 w_51_1 ∧
    scope_1316.constraints_5 w_54_0 w_51_0 w_52_0 w_53_0 w_55_0 w_56_0 ∧
    scope_1316.constraints_6 backend hashModel params i_0 i_1 i_2 w_22_0 w_57_0 w_51_1 w_52_0 w_53_0 w_55_0 w_56_0 w_58_0 w_59_0 w_60_0 w_61_0 w_61_1 w_62_0 w_63_0 w_64_0 w_65_0 w_66_0 w_67_0 w_68_0 w_68_1 w_69_0 ∧
    scope_1316.constraints_7 backend hashModel params i_0 i_1 i_2 w_2_0 w_3_0 w_4_0 w_22_0 w_54_0 w_57_0 w_74_0 w_75_0 w_76_0 w_77_0 w_1_0 w_43_0 w_43_1 w_43_2 w_43_3 w_68_0 w_68_1 w_69_0 w_70_0 w_71_0 w_72_0 w_73_0 w_73_1 w_73_2 w_73_3 w_78_0 w_78_1 w_78_2 w_78_3 ∧
    scope_1316.constraints_8 w_81_0 w_85_0 w_89_0 w_93_0 outputs

def scope_1316 (backend : MxxRuntime.BackendContext) (hashModel : MxxRuntime.HashModel) (params : Params) (i_0 : Nat) (i_1 : Nat) (i_2 : Nat) (inputs : (scope_1316.InputType)) (outputs : mxxMat1 × mxxMat1 × mxxMat1 × mxxMat1 × Unit) : Prop :=
  ∃ witness : scope_1316.Witness,
    scope_1316.body backend hashModel params i_0 i_1 i_2 inputs outputs witness

abbrev parallel_parallel_generatedRoot_100_197.InputType : Type :=
  (Fin 1 → mxxMat0) × (Fin 1 → MxxRuntime.TrapdoorValue (mxxMat0) Unit) × mxxMat1 × ByteArray × mxxMat0 × (Fin 35200 → Int) × Int × (Fin 35200 → Int) × Int × ByteArray × (Fin 17600 → mxxMat1) × (Fin 17600 → mxxMat1) × (Fin 17600 → mxxMat1) × (Fin 17600 → mxxMat1) × (Fin 8 → mxxMat1) × (Fin 8 → mxxMat1) × (Fin 8 → mxxMat1) × (Fin 8 → mxxMat1) × (Fin 8 → mxxMat1) × (Fin 8 → mxxMat1) × (Fin 8 → mxxMat1) × (Fin 8 → mxxMat1) × (Fin 176000 → Int) × Int × (Fin 176000 → Int) × Int × (Fin 88000 → mxxMat1) × (Fin 88000 → mxxMat1) × (Fin 88000 → mxxMat1) × (Fin 88000 → mxxMat1) × (Fin 8 → mxxMat1) × (Fin 8 → mxxMat1) × (Fin 8 → mxxMat1) × (Fin 8 → mxxMat1) × mxxMat1 × Unit

set_option genInjectivity false in
set_option genSizeOf false in
structure parallel_parallel_generatedRoot_100_197.Witness where
  w_1_0 : mxxMat0
  w_3_0 : MxxRuntime.TrapdoorValue (mxxMat0) Unit
  w_6_0 : mxxMat1
  w_7_0 : mxxMat2
  w_9_0 : mxxMat8
  w_10_0 : mxxMat8
  w_12_0 : mxxMat10
  w_13_0 : mxxMat10
  w_27_0 : mxxMat1
  w_28_0 : mxxMat1
  w_29_0 : mxxMat1
  w_30_0 : mxxMat1
  w_33_0 : mxxMat3
  w_34_0 : mxxMat4
  w_35_0 : mxxMat4
  w_44_0 : Int
  w_49_0 : Int
  w_50_0 : Fin 50 → mxxMat2
  w_50_1 : Fin 50 → mxxMat2
  w_51_0 : mxxMat2
  w_52_0 : mxxMat2
  w_54_0 : mxxMat2
  w_55_0 : mxxMat2
  w_57_0 : mxxMat2
  w_57_1 : mxxMat2
  w_58_0 : mxxMat1
  w_60_0 : mxxMat1
  w_63_0 : mxxMat1
  w_65_0 : mxxMat1
  w_66_0 : mxxMat1
  w_67_0 : mxxMat1
  w_68_0 : Fin 50 → mxxMat2
  w_68_1 : Fin 50 → mxxMat2
  w_69_0 : mxxMat2
  w_70_0 : mxxMat2
  w_72_0 : mxxMat2
  w_73_0 : mxxMat2
  w_75_0 : mxxMat2
  w_75_1 : mxxMat2
  w_76_0 : mxxMat1
  w_77_0 : mxxMat1
  w_78_0 : mxxMat1
  w_79_0 : mxxMat1
  w_80_0 : mxxMat1
  w_80_1 : mxxMat1
  w_80_2 : mxxMat1
  w_80_3 : mxxMat1
  w_81_0 : Fin 50 → mxxMat2
  w_81_1 : Fin 50 → mxxMat2
  w_82_0 : mxxMat2
  w_83_0 : mxxMat2
  w_85_0 : mxxMat2
  w_86_0 : mxxMat2
  w_88_0 : mxxMat2
  w_88_1 : mxxMat2
  w_89_0 : mxxMat1
  w_90_0 : mxxMat1
  w_93_0 : mxxMat1
  w_95_0 : mxxMat1
  w_96_0 : mxxMat1
  w_97_0 : mxxMat1
  w_98_0 : Fin 50 → mxxMat2
  w_98_1 : Fin 50 → mxxMat2
  w_99_0 : mxxMat2
  w_100_0 : mxxMat2
  w_102_0 : mxxMat2
  w_103_0 : mxxMat2
  w_105_0 : mxxMat2
  w_105_1 : mxxMat2
  w_106_0 : mxxMat1
  w_107_0 : mxxMat1
  w_108_0 : mxxMat1
  w_109_0 : mxxMat1
  w_110_0 : mxxMat1
  w_110_1 : mxxMat1
  w_110_2 : mxxMat1
  w_110_3 : mxxMat1
  w_115_0 : mxxMat1
  w_115_1 : mxxMat1
  w_115_2 : mxxMat1
  w_115_3 : mxxMat1
  w_120_0 : mxxMat1
  w_120_1 : mxxMat1
  w_120_2 : mxxMat1
  w_120_3 : mxxMat1
  w_129_0 : mxxMat1
  w_129_1 : mxxMat1
  w_129_2 : mxxMat1
  w_129_3 : mxxMat1
  w_130_0 : mxxMat1
  w_131_0 : mxxMat1
  w_132_0 : mxxMat11
  w_133_0 : mxxMat11
  w_136_0 : mxxMat4
  w_137_0 : mxxMat4
  w_145_0 : Int
  w_150_0 : Int
  w_151_0 : Fin 50 → mxxMat2
  w_151_1 : Fin 50 → mxxMat2
  w_152_0 : mxxMat2
  w_153_0 : mxxMat2
  w_155_0 : mxxMat2
  w_156_0 : mxxMat2
  w_158_0 : mxxMat2
  w_158_1 : mxxMat2
  w_159_0 : mxxMat1
  w_160_0 : mxxMat1
  w_163_0 : mxxMat1
  w_165_0 : mxxMat1
  w_166_0 : mxxMat1
  w_167_0 : mxxMat1
  w_168_0 : Fin 50 → mxxMat2
  w_168_1 : Fin 50 → mxxMat2
  w_169_0 : mxxMat2
  w_170_0 : mxxMat2
  w_172_0 : mxxMat2
  w_173_0 : mxxMat2
  w_175_0 : mxxMat2
  w_175_1 : mxxMat2
  w_176_0 : mxxMat1
  w_177_0 : mxxMat1
  w_178_0 : mxxMat1
  w_179_0 : mxxMat1
  w_180_0 : mxxMat1
  w_180_1 : mxxMat1
  w_180_2 : mxxMat1
  w_180_3 : mxxMat1
  w_181_0 : Fin 50 → mxxMat2
  w_181_1 : Fin 50 → mxxMat2
  w_182_0 : mxxMat2
  w_183_0 : mxxMat2
  w_185_0 : mxxMat2
  w_186_0 : mxxMat2
  w_188_0 : mxxMat2
  w_188_1 : mxxMat2
  w_189_0 : mxxMat1
  w_190_0 : mxxMat1
  w_193_0 : mxxMat1
  w_195_0 : mxxMat1
  w_196_0 : mxxMat1
  w_197_0 : mxxMat1
  w_198_0 : Fin 50 → mxxMat2
  w_198_1 : Fin 50 → mxxMat2
  w_199_0 : mxxMat2
  w_200_0 : mxxMat2
  w_202_0 : mxxMat2
  w_203_0 : mxxMat2
  w_205_0 : mxxMat2
  w_205_1 : mxxMat2
  w_206_0 : mxxMat1
  w_207_0 : mxxMat1
  w_208_0 : mxxMat1
  w_209_0 : mxxMat1
  w_210_0 : mxxMat1
  w_210_1 : mxxMat1
  w_210_2 : mxxMat1
  w_210_3 : mxxMat1
  w_215_0 : mxxMat1
  w_215_1 : mxxMat1
  w_215_2 : mxxMat1
  w_215_3 : mxxMat1
  w_224_0 : mxxMat1
  w_224_1 : mxxMat1
  w_224_2 : mxxMat1
  w_224_3 : mxxMat1
  w_227_0 : mxxMat3
  w_228_0 : mxxMat4
  w_229_0 : mxxMat4
  w_233_0 : mxxMat1
  w_234_0 : mxxMat2
  w_236_0 : mxxMat1
  w_244_0 : mxxMat8
  w_245_0 : mxxMat7

abbrev parallel_parallel_generatedRoot_100_197.constraints_20 (backend : MxxRuntime.BackendContext) (w_1_0 : mxxMat0) (w_3_0 : MxxRuntime.TrapdoorValue (mxxMat0) Unit) (w_25_0 : Int) (w_26_0 : mxxMat1) (w_231_0 : mxxMat3) (w_236_0 : mxxMat1) (w_243_0 : mxxMat3) (w_244_0 : mxxMat8) (w_245_0 : mxxMat7) (outputs : mxxMat7) : Prop :=
  0 ≤ w_25_0 ∧
  w_25_0 < 2 ∧
  2 = 2 ∧
  MxxRuntime.select w_25_0 [w_26_0, w_26_0] w_236_0 ∧
  MxxRuntime.concatRows w_231_0 w_243_0 w_244_0 ∧
  0 ≤ (22011706) ∧
  MxxRuntime.preimageRunsDispatched backend w_1_0 w_3_0 w_244_0 (Int.toNat (22011706)) w_245_0 ∧
  outputs = w_245_0

abbrev parallel_parallel_generatedRoot_100_197.constraints_19 (backend : MxxRuntime.BackendContext) (hashModel : MxxRuntime.HashModel) (params : Params) (i_0 : Nat) (i_1 : Nat) (w_5_0 : ByteArray) (w_59_0 : ByteArray) (w_141_0 : Fin 176000 → Int) (w_142_0 : Int) (w_146_0 : Fin 176000 → Int) (w_147_0 : Int) (w_161_0 : Fin 88000 → mxxMat1) (w_164_0 : Fin 88000 → mxxMat1) (w_191_0 : Fin 88000 → mxxMat1) (w_194_0 : Fin 88000 → mxxMat1) (w_211_0 : Fin 8 → mxxMat1) (w_212_0 : Fin 8 → mxxMat1) (w_213_0 : Fin 8 → mxxMat1) (w_214_0 : Fin 8 → mxxMat1) (w_232_0 : mxxMat1) (w_217_0 : mxxMat1) (w_219_0 : mxxMat1) (w_221_0 : mxxMat1) (w_223_0 : mxxMat1) (w_224_0 : mxxMat1) (w_224_1 : mxxMat1) (w_224_2 : mxxMat1) (w_224_3 : mxxMat1) (w_226_0 : mxxMat3) (w_227_0 : mxxMat3) (w_228_0 : mxxMat4) (w_229_0 : mxxMat4) (w_233_0 : mxxMat1) (w_234_0 : mxxMat2) : Prop :=
  (8) ≠ 0 ∧
  (5500) ≠ 0 ∧
  (5500) ≠ 0 ∧
  (5) ≠ 0 ∧
  (25) ≠ 0 ∧
  (5500) ≠ 0 ∧
  (5) ≠ 0 ∧
  (5500) ≠ 0 ∧
  (5) ≠ 0 ∧
  (25) ≠ 0 ∧
  (8) ≠ 0 ∧
  (5500) ≠ 0 ∧
  (5500) ≠ 0 ∧
  (5) ≠ 0 ∧
  (25) ≠ 0 ∧
  (5500) ≠ 0 ∧
  (5) ≠ 0 ∧
  (5500) ≠ 0 ∧
  (5) ≠ 0 ∧
  (25) ≠ 0 ∧
  (8) ≠ 0 ∧
  (5500) ≠ 0 ∧
  0 ≤ ((-1 + (Int.fdiv (44000) (5500)))) ∧
  MxxIR.IterRuns (fun (i : Nat) (current next : mxxMat1 × mxxMat1 × mxxMat1 × mxxMat1 × Unit) => scope_1316 backend hashModel params i_0 i_1 i (current.1, (current.2.1, (current.2.2.1, (current.2.2.2.1, (w_5_0, (w_141_0, (w_142_0, (w_146_0, (w_147_0, (w_59_0, (w_161_0, (w_164_0, (w_191_0, (w_194_0, (w_211_0, (w_212_0, (w_213_0, (w_214_0, ())))))))))))))))))) next) (Int.toNat ((-1 + (Int.fdiv (44000) (5500))))) (w_217_0, (w_219_0, (w_221_0, (w_223_0, ())))) (w_224_0, (w_224_1, (w_224_2, (w_224_3, ())))) ∧
  0 ≤ (0) ∧
  (0) ≤ 4294967295 ∧
  MxxRuntime.centeredRebaseRuns w_226_0 w_227_0 ∧
  MxxRuntime.gadgetDecomposeRuns backend 4096 25 w_227_0 w_228_0 ∧
  MxxRuntime.compactCenteredRebaseRuns 2048 w_228_0 w_229_0 ∧
  (2) ≠ 0 ∧
  MxxRuntime.hashSample (hashModel) ([114, 110, 115, 45, 98, 103, 103, 47, 114, 111, 111, 116, 45, 105, 110, 112, 117, 116, 47, 100, 105, 111, 50, 47, 108, 97, 98, 101, 108, 45, 48]) ([.bytes [109, 101, 109, 98, 101, 114], .integer (1), .bytes [100, 111, 109, 97, 105, 110], .u64Le ((Int.fdiv ((Int.ofNat i_0)) (2))), .bytes [99, 111, 109, 112, 111, 110, 101, 110, 116], .u64Le (3)]) (w_5_0) w_233_0 ∧
  MxxRuntime.concatColumns w_232_0 w_233_0 w_234_0

abbrev parallel_parallel_generatedRoot_100_197.constraints_18 (backend : MxxRuntime.BackendContext) (hashModel : MxxRuntime.HashModel) (params : Params) (i_0 : Nat) (i_1 : Nat) (w_5_0 : ByteArray) (w_59_0 : ByteArray) (w_141_0 : Fin 176000 → Int) (w_142_0 : Int) (w_191_0 : Fin 88000 → mxxMat1) (w_194_0 : Fin 88000 → mxxMat1) (w_211_0 : Fin 8 → mxxMat1) (w_212_0 : Fin 8 → mxxMat1) (w_213_0 : Fin 8 → mxxMat1) (w_214_0 : Fin 8 → mxxMat1) (w_140_0 : mxxMat1) (w_180_0 : mxxMat1) (w_180_1 : mxxMat1) (w_180_2 : mxxMat1) (w_180_3 : mxxMat1) (w_205_1 : mxxMat2) (w_206_0 : mxxMat1) (w_207_0 : mxxMat1) (w_208_0 : mxxMat1) (w_209_0 : mxxMat1) (w_210_0 : mxxMat1) (w_210_1 : mxxMat1) (w_210_2 : mxxMat1) (w_210_3 : mxxMat1) (w_215_0 : mxxMat1) (w_215_1 : mxxMat1) (w_215_2 : mxxMat1) (w_215_3 : mxxMat1) : Prop :=
  25 ≤ 50 ∧
  MxxRuntime.sliceMatrix w_205_1 0 1 0 25 w_208_0 ∧
  0 ≤ 0 ∧
  0 < 1 ∧
  1 ≤ 1 ∧
  0 ≤ 25 ∧
  25 < 50 ∧
  50 ≤ 50 ∧
  MxxRuntime.sliceMatrix w_205_1 0 1 25 50 w_209_0 ∧
  0 ≤ (1) ∧
  MxxIR.IterRuns (fun (i : Nat) (current next : mxxMat1 × mxxMat1 × mxxMat1 × mxxMat1 × Unit) => scope_1314 backend hashModel params i_0 i_1 i (current.1, (current.2.1, (current.2.2.1, (current.2.2.2.1, (w_5_0, (w_141_0, (w_142_0, (w_180_0, (w_180_1, (w_180_2, (w_180_3, (w_59_0, (w_191_0, (w_194_0, ())))))))))))))) next) (Int.toNat (1)) (w_206_0, (w_207_0, (w_208_0, (w_209_0, ())))) (w_210_0, (w_210_1, (w_210_2, (w_210_3, ())))) ∧
  0 ≤ (8) ∧
  MxxIR.IterRuns (fun (i : Nat) (current next : mxxMat1 × mxxMat1 × mxxMat1 × mxxMat1 × Unit) => scope_1315 backend hashModel params i_0 i_1 i (current.1, (current.2.1, (current.2.2.1, (current.2.2.2.1, (w_5_0, (w_210_0, (w_211_0, (w_212_0, (w_210_1, (w_213_0, (w_214_0, (w_210_2, (w_210_3, ()))))))))))))) next) (Int.toNat (8)) (w_140_0, (w_140_0, (w_140_0, (w_140_0, ())))) (w_215_0, (w_215_1, (w_215_2, (w_215_3, ())))) ∧
  (5500) ≠ 0 ∧
  (5500) ≠ 0 ∧
  (5) ≠ 0 ∧
  (25) ≠ 0 ∧
  (5500) ≠ 0 ∧
  (5) ≠ 0 ∧
  (5500) ≠ 0 ∧
  (5) ≠ 0 ∧
  (25) ≠ 0 ∧
  (8) ≠ 0 ∧
  (5500) ≠ 0 ∧
  (5500) ≠ 0 ∧
  (5) ≠ 0 ∧
  (25) ≠ 0 ∧
  (5500) ≠ 0 ∧
  (5) ≠ 0 ∧
  (5500) ≠ 0 ∧
  (5) ≠ 0 ∧
  (25) ≠ 0

abbrev parallel_parallel_generatedRoot_100_197.constraints_17 (backend : MxxRuntime.BackendContext) (hashModel : MxxRuntime.HashModel) (params : Params) (i_0 : Nat) (i_1 : Nat) (w_59_0 : ByteArray) (w_188_1 : mxxMat2) (w_189_0 : mxxMat1) (w_190_0 : mxxMat1) (w_193_0 : mxxMat1) (w_195_0 : mxxMat1) (w_196_0 : mxxMat1) (w_197_0 : mxxMat1) (w_198_0 : Fin 50 → mxxMat2) (w_198_1 : Fin 50 → mxxMat2) (w_199_0 : mxxMat2) (w_200_0 : mxxMat2) (w_201_0 : mxxMat2) (w_202_0 : mxxMat2) (w_203_0 : mxxMat2) (w_204_0 : mxxMat2) (w_205_0 : mxxMat2) (w_205_1 : mxxMat2) (w_206_0 : mxxMat1) (w_207_0 : mxxMat1) : Prop :=
  1 ≤ 1 ∧
  0 ≤ 25 ∧
  25 < 50 ∧
  50 ≤ 50 ∧
  MxxRuntime.sliceMatrix w_188_1 0 1 25 50 w_197_0 ∧
  (50) = 50 ∧
  (∀ i : Fin 50, scope_644 backend hashModel params i_0 i_1 i (w_189_0, (w_59_0, (w_190_0, (w_193_0, (w_195_0, (w_196_0, (w_197_0, ()))))))) ((w_198_0 i), ((w_198_1 i), ()))) ∧
  MxxRuntime.familyGetStatic w_198_0 (0) w_199_0 ∧
  MxxRuntime.familyGetStatic w_198_0 (1) w_200_0 ∧
  MxxRuntime.familyGetStatic w_198_1 (0) w_202_0 ∧
  MxxRuntime.familyGetStatic w_198_1 (1) w_203_0 ∧
  0 ≤ (48) ∧
  MxxIR.IterRuns (fun (i : Nat) (current next : mxxMat2 × mxxMat2 × Unit) => scope_1313 backend hashModel params i_0 i_1 i (current.1, (current.2.1, (w_198_0, (w_198_1, ())))) next) (Int.toNat (48)) (w_201_0, (w_204_0, ())) (w_205_0, (w_205_1, ())) ∧
  0 ≤ 0 ∧
  0 < 1 ∧
  1 ≤ 1 ∧
  0 ≤ 0 ∧
  0 < 25 ∧
  25 ≤ 50 ∧
  MxxRuntime.sliceMatrix w_205_0 0 1 0 25 w_206_0 ∧
  0 ≤ 0 ∧
  0 < 1 ∧
  1 ≤ 1 ∧
  0 ≤ 25 ∧
  25 < 50 ∧
  50 ≤ 50 ∧
  MxxRuntime.sliceMatrix w_205_0 0 1 25 50 w_207_0 ∧
  0 ≤ 0 ∧
  0 < 1 ∧
  1 ≤ 1 ∧
  0 ≤ 0 ∧
  0 < 25

abbrev parallel_parallel_generatedRoot_100_197.constraints_16 (w_191_0 : Fin 88000 → mxxMat1) (w_194_0 : Fin 88000 → mxxMat1) (w_188_1 : mxxMat2) (w_192_0 : Int) (w_193_0 : mxxMat1) (w_195_0 : mxxMat1) (w_196_0 : mxxMat1) : Prop :=
  (25) ≠ 0 ∧
  (5500) ≠ 0 ∧
  (5) ≠ 0 ∧
  (5500) ≠ 0 ∧
  (5) ≠ 0 ∧
  (25) ≠ 0 ∧
  (44000) ≠ 0 ∧
  (5500) ≠ 0 ∧
  (5500) ≠ 0 ∧
  (5) ≠ 0 ∧
  (25) ≠ 0 ∧
  (5500) ≠ 0 ∧
  (5) ≠ 0 ∧
  (5500) ≠ 0 ∧
  (5) ≠ 0 ∧
  (25) ≠ 0 ∧
  (44000) ≠ 0 ∧
  0 ≤ w_192_0 ∧
  w_192_0 < 88000 ∧
  MxxRuntime.familyGetDynamic w_191_0 w_192_0 w_193_0 ∧
  0 ≤ w_192_0 ∧
  w_192_0 < 88000 ∧
  MxxRuntime.familyGetDynamic w_194_0 w_192_0 w_195_0 ∧
  0 ≤ 0 ∧
  0 < 1 ∧
  1 ≤ 1 ∧
  0 ≤ 0 ∧
  0 < 25 ∧
  25 ≤ 50 ∧
  MxxRuntime.sliceMatrix w_188_1 0 1 0 25 w_196_0 ∧
  0 ≤ 0 ∧
  0 < 1

abbrev parallel_parallel_generatedRoot_100_197.constraints_15 (backend : MxxRuntime.BackendContext) (hashModel : MxxRuntime.HashModel) (params : Params) (i_0 : Nat) (i_1 : Nat) (w_5_0 : ByteArray) (w_59_0 : ByteArray) (w_146_0 : Fin 176000 → Int) (w_147_0 : Int) (w_161_0 : Fin 88000 → mxxMat1) (w_164_0 : Fin 88000 → mxxMat1) (w_145_0 : Int) (w_175_1 : mxxMat2) (w_176_0 : mxxMat1) (w_177_0 : mxxMat1) (w_178_0 : mxxMat1) (w_179_0 : mxxMat1) (w_180_0 : mxxMat1) (w_180_1 : mxxMat1) (w_180_2 : mxxMat1) (w_180_3 : mxxMat1) (w_181_0 : Fin 50 → mxxMat2) (w_181_1 : Fin 50 → mxxMat2) (w_182_0 : mxxMat2) (w_183_0 : mxxMat2) (w_184_0 : mxxMat2) (w_185_0 : mxxMat2) (w_186_0 : mxxMat2) (w_187_0 : mxxMat2) (w_188_0 : mxxMat2) (w_188_1 : mxxMat2) (w_189_0 : mxxMat1) (w_190_0 : mxxMat1) : Prop :=
  1 ≤ 1 ∧
  0 ≤ 25 ∧
  25 < 50 ∧
  50 ≤ 50 ∧
  MxxRuntime.sliceMatrix w_175_1 0 1 25 50 w_179_0 ∧
  0 ≤ (1) ∧
  MxxIR.IterRuns (fun (i : Nat) (current next : mxxMat1 × mxxMat1 × mxxMat1 × mxxMat1 × Unit) => scope_1311 backend hashModel params i_0 i_1 i (current.1, (current.2.1, (current.2.2.1, (current.2.2.2.1, (w_5_0, (w_146_0, (w_147_0, (w_59_0, (w_161_0, (w_164_0, ())))))))))) next) (Int.toNat (1)) (w_176_0, (w_177_0, (w_178_0, (w_179_0, ())))) (w_180_0, (w_180_1, (w_180_2, (w_180_3, ())))) ∧
  (50) = 50 ∧
  (∀ i : Fin 50, scope_643 backend hashModel params i_0 i_1 i (w_5_0, (w_145_0, (w_180_0, (w_180_1, (w_180_2, (w_180_3, ())))))) ((w_181_0 i), ((w_181_1 i), ()))) ∧
  MxxRuntime.familyGetStatic w_181_0 (0) w_182_0 ∧
  MxxRuntime.familyGetStatic w_181_0 (1) w_183_0 ∧
  MxxRuntime.familyGetStatic w_181_1 (0) w_185_0 ∧
  MxxRuntime.familyGetStatic w_181_1 (1) w_186_0 ∧
  0 ≤ (48) ∧
  MxxIR.IterRuns (fun (i : Nat) (current next : mxxMat2 × mxxMat2 × Unit) => scope_1312 backend hashModel params i_0 i_1 i (current.1, (current.2.1, (w_181_0, (w_181_1, ())))) next) (Int.toNat (48)) (w_184_0, (w_187_0, ())) (w_188_0, (w_188_1, ())) ∧
  0 ≤ 0 ∧
  0 < 1 ∧
  1 ≤ 1 ∧
  0 ≤ 0 ∧
  0 < 25 ∧
  25 ≤ 50 ∧
  MxxRuntime.sliceMatrix w_188_0 0 1 0 25 w_189_0 ∧
  0 ≤ 0 ∧
  0 < 1 ∧
  1 ≤ 1 ∧
  0 ≤ 25 ∧
  25 < 50 ∧
  50 ≤ 50 ∧
  MxxRuntime.sliceMatrix w_188_0 0 1 25 50 w_190_0 ∧
  (5500) ≠ 0 ∧
  (5500) ≠ 0 ∧
  (5) ≠ 0

abbrev parallel_parallel_generatedRoot_100_197.constraints_14 (backend : MxxRuntime.BackendContext) (hashModel : MxxRuntime.HashModel) (params : Params) (i_0 : Nat) (i_1 : Nat) (w_59_0 : ByteArray) (w_158_1 : mxxMat2) (w_159_0 : mxxMat1) (w_160_0 : mxxMat1) (w_163_0 : mxxMat1) (w_165_0 : mxxMat1) (w_166_0 : mxxMat1) (w_167_0 : mxxMat1) (w_168_0 : Fin 50 → mxxMat2) (w_168_1 : Fin 50 → mxxMat2) (w_169_0 : mxxMat2) (w_170_0 : mxxMat2) (w_171_0 : mxxMat2) (w_172_0 : mxxMat2) (w_173_0 : mxxMat2) (w_174_0 : mxxMat2) (w_175_0 : mxxMat2) (w_175_1 : mxxMat2) (w_176_0 : mxxMat1) (w_177_0 : mxxMat1) (w_178_0 : mxxMat1) : Prop :=
  MxxRuntime.sliceMatrix w_158_1 0 1 25 50 w_167_0 ∧
  (50) = 50 ∧
  (∀ i : Fin 50, scope_642 backend hashModel params i_0 i_1 i (w_159_0, (w_59_0, (w_160_0, (w_163_0, (w_165_0, (w_166_0, (w_167_0, ()))))))) ((w_168_0 i), ((w_168_1 i), ()))) ∧
  MxxRuntime.familyGetStatic w_168_0 (0) w_169_0 ∧
  MxxRuntime.familyGetStatic w_168_0 (1) w_170_0 ∧
  MxxRuntime.familyGetStatic w_168_1 (0) w_172_0 ∧
  MxxRuntime.familyGetStatic w_168_1 (1) w_173_0 ∧
  0 ≤ (48) ∧
  MxxIR.IterRuns (fun (i : Nat) (current next : mxxMat2 × mxxMat2 × Unit) => scope_1310 backend hashModel params i_0 i_1 i (current.1, (current.2.1, (w_168_0, (w_168_1, ())))) next) (Int.toNat (48)) (w_171_0, (w_174_0, ())) (w_175_0, (w_175_1, ())) ∧
  0 ≤ 0 ∧
  0 < 1 ∧
  1 ≤ 1 ∧
  0 ≤ 0 ∧
  0 < 25 ∧
  25 ≤ 50 ∧
  MxxRuntime.sliceMatrix w_175_0 0 1 0 25 w_176_0 ∧
  0 ≤ 0 ∧
  0 < 1 ∧
  1 ≤ 1 ∧
  0 ≤ 25 ∧
  25 < 50 ∧
  50 ≤ 50 ∧
  MxxRuntime.sliceMatrix w_175_0 0 1 25 50 w_177_0 ∧
  0 ≤ 0 ∧
  0 < 1 ∧
  1 ≤ 1 ∧
  0 ≤ 0 ∧
  0 < 25 ∧
  25 ≤ 50 ∧
  MxxRuntime.sliceMatrix w_175_1 0 1 0 25 w_178_0 ∧
  0 ≤ 0 ∧
  0 < 1

abbrev parallel_parallel_generatedRoot_100_197.constraints_13 (w_161_0 : Fin 88000 → mxxMat1) (w_164_0 : Fin 88000 → mxxMat1) (w_158_1 : mxxMat2) (w_162_0 : Int) (w_163_0 : mxxMat1) (w_165_0 : mxxMat1) (w_166_0 : mxxMat1) : Prop :=
  (5) ≠ 0 ∧
  (25) ≠ 0 ∧
  (44000) ≠ 0 ∧
  (5500) ≠ 0 ∧
  (5500) ≠ 0 ∧
  (5) ≠ 0 ∧
  (25) ≠ 0 ∧
  (5500) ≠ 0 ∧
  (5) ≠ 0 ∧
  (5500) ≠ 0 ∧
  (5) ≠ 0 ∧
  (25) ≠ 0 ∧
  (44000) ≠ 0 ∧
  0 ≤ w_162_0 ∧
  w_162_0 < 88000 ∧
  MxxRuntime.familyGetDynamic w_161_0 w_162_0 w_163_0 ∧
  0 ≤ w_162_0 ∧
  w_162_0 < 88000 ∧
  MxxRuntime.familyGetDynamic w_164_0 w_162_0 w_165_0 ∧
  0 ≤ 0 ∧
  0 < 1 ∧
  1 ≤ 1 ∧
  0 ≤ 0 ∧
  0 < 25 ∧
  25 ≤ 50 ∧
  MxxRuntime.sliceMatrix w_158_1 0 1 0 25 w_166_0 ∧
  0 ≤ 0 ∧
  0 < 1 ∧
  1 ≤ 1 ∧
  0 ≤ 25 ∧
  25 < 50 ∧
  50 ≤ 50

abbrev parallel_parallel_generatedRoot_100_197.constraints_12 (backend : MxxRuntime.BackendContext) (hashModel : MxxRuntime.HashModel) (params : Params) (i_0 : Nat) (i_1 : Nat) (w_5_0 : ByteArray) (w_146_0 : Fin 176000 → Int) (w_149_0 : Int) (w_150_0 : Int) (w_151_0 : Fin 50 → mxxMat2) (w_151_1 : Fin 50 → mxxMat2) (w_152_0 : mxxMat2) (w_153_0 : mxxMat2) (w_154_0 : mxxMat2) (w_155_0 : mxxMat2) (w_156_0 : mxxMat2) (w_157_0 : mxxMat2) (w_158_0 : mxxMat2) (w_158_1 : mxxMat2) (w_159_0 : mxxMat1) (w_160_0 : mxxMat1) : Prop :=
  0 ≤ w_149_0 ∧
  w_149_0 < 176000 ∧
  MxxRuntime.familyGetDynamic w_146_0 w_149_0 w_150_0 ∧
  (50) = 50 ∧
  (∀ i : Fin 50, scope_641 backend hashModel params i_0 i_1 i (w_5_0, (w_150_0, ())) ((w_151_0 i), ((w_151_1 i), ()))) ∧
  MxxRuntime.familyGetStatic w_151_0 (0) w_152_0 ∧
  MxxRuntime.familyGetStatic w_151_0 (1) w_153_0 ∧
  MxxRuntime.familyGetStatic w_151_1 (0) w_155_0 ∧
  MxxRuntime.familyGetStatic w_151_1 (1) w_156_0 ∧
  0 ≤ (48) ∧
  MxxIR.IterRuns (fun (i : Nat) (current next : mxxMat2 × mxxMat2 × Unit) => scope_1309 backend hashModel params i_0 i_1 i (current.1, (current.2.1, (w_151_0, (w_151_1, ())))) next) (Int.toNat (48)) (w_154_0, (w_157_0, ())) (w_158_0, (w_158_1, ())) ∧
  0 ≤ 0 ∧
  0 < 1 ∧
  1 ≤ 1 ∧
  0 ≤ 0 ∧
  0 < 25 ∧
  25 ≤ 50 ∧
  MxxRuntime.sliceMatrix w_158_0 0 1 0 25 w_159_0 ∧
  0 ≤ 0 ∧
  0 < 1 ∧
  1 ≤ 1 ∧
  0 ≤ 25 ∧
  25 < 50 ∧
  50 ≤ 50 ∧
  MxxRuntime.sliceMatrix w_158_0 0 1 25 50 w_160_0 ∧
  (5500) ≠ 0 ∧
  (5500) ≠ 0 ∧
  (5) ≠ 0 ∧
  (25) ≠ 0 ∧
  (5500) ≠ 0 ∧
  (5) ≠ 0 ∧
  (5500) ≠ 0

abbrev parallel_parallel_generatedRoot_100_197.constraints_11 (w_141_0 : Fin 176000 → Int) (w_144_0 : Int) (w_145_0 : Int) : Prop :=
  (5500) ≠ 0 ∧
  (5) ≠ 0 ∧
  (25) ≠ 0 ∧
  (5500) ≠ 0 ∧
  (5) ≠ 0 ∧
  (5500) ≠ 0 ∧
  (5) ≠ 0 ∧
  (25) ≠ 0 ∧
  (44000) ≠ 0 ∧
  0 ≤ w_144_0 ∧
  w_144_0 < 176000 ∧
  MxxRuntime.familyGetDynamic w_141_0 w_144_0 w_145_0 ∧
  (5500) ≠ 0 ∧
  (5500) ≠ 0 ∧
  (5) ≠ 0 ∧
  (25) ≠ 0 ∧
  (5500) ≠ 0 ∧
  (5) ≠ 0 ∧
  (5500) ≠ 0 ∧
  (5) ≠ 0 ∧
  (25) ≠ 0 ∧
  (44000) ≠ 0 ∧
  (5500) ≠ 0 ∧
  (5500) ≠ 0 ∧
  (5) ≠ 0 ∧
  (25) ≠ 0 ∧
  (5500) ≠ 0 ∧
  (5) ≠ 0 ∧
  (5500) ≠ 0 ∧
  (5) ≠ 0 ∧
  (25) ≠ 0 ∧
  (44000) ≠ 0

abbrev parallel_parallel_generatedRoot_100_197.constraints_10 (backend : MxxRuntime.BackendContext) (hashModel : MxxRuntime.HashModel) (params : Params) (i_0 : Nat) (i_1 : Nat) (w_5_0 : ByteArray) (w_40_0 : Fin 35200 → Int) (w_41_0 : Int) (w_45_0 : Fin 35200 → Int) (w_46_0 : Int) (w_59_0 : ByteArray) (w_61_0 : Fin 17600 → mxxMat1) (w_64_0 : Fin 17600 → mxxMat1) (w_91_0 : Fin 17600 → mxxMat1) (w_94_0 : Fin 17600 → mxxMat1) (w_111_0 : Fin 8 → mxxMat1) (w_112_0 : Fin 8 → mxxMat1) (w_113_0 : Fin 8 → mxxMat1) (w_114_0 : Fin 8 → mxxMat1) (w_116_0 : Fin 8 → mxxMat1) (w_117_0 : Fin 8 → mxxMat1) (w_118_0 : Fin 8 → mxxMat1) (w_119_0 : Fin 8 → mxxMat1) (w_122_0 : mxxMat1) (w_124_0 : mxxMat1) (w_126_0 : mxxMat1) (w_128_0 : mxxMat1) (w_129_0 : mxxMat1) (w_129_1 : mxxMat1) (w_129_2 : mxxMat1) (w_129_3 : mxxMat1) (w_130_0 : mxxMat1) (w_131_0 : mxxMat1) (w_132_0 : mxxMat11) (w_133_0 : mxxMat11) (w_135_0 : mxxMat3) (w_136_0 : mxxMat4) (w_137_0 : mxxMat4) : Prop :=
  (8) ≠ 0 ∧
  (1100) ≠ 0 ∧
  (1100) ≠ 0 ∧
  (5) ≠ 0 ∧
  (25) ≠ 0 ∧
  (1100) ≠ 0 ∧
  (5) ≠ 0 ∧
  (25) ≠ 0 ∧
  (8) ≠ 0 ∧
  (1100) ≠ 0 ∧
  0 ≤ ((-1 + (Int.fdiv (8800) (1100)))) ∧
  MxxIR.IterRuns (fun (i : Nat) (current next : mxxMat1 × mxxMat1 × mxxMat1 × mxxMat1 × Unit) => scope_1308 backend hashModel params i_0 i_1 i (current.1, (current.2.1, (current.2.2.1, (current.2.2.2.1, (w_5_0, (w_40_0, (w_41_0, (w_45_0, (w_46_0, (w_59_0, (w_61_0, (w_64_0, (w_91_0, (w_94_0, (w_111_0, (w_112_0, (w_113_0, (w_114_0, (w_116_0, (w_117_0, (w_118_0, (w_119_0, ())))))))))))))))))))))) next) (Int.toNat ((-1 + (Int.fdiv (8800) (1100))))) (w_122_0, (w_124_0, (w_126_0, (w_128_0, ())))) (w_129_0, (w_129_1, (w_129_2, (w_129_3, ())))) ∧
  MxxRuntime.gadgetMatrixRuns backend 4096 25 w_130_0 ∧
  MxxRuntime.centeredRebaseRuns w_130_0 w_131_0 ∧
  MxxRuntime.gadgetDecomposeRuns backend 4096 25 w_131_0 w_132_0 ∧
  MxxRuntime.compactCenteredRebaseRuns 2048 w_132_0 w_133_0 ∧
  (5) ≠ 0 ∧
  0 ≤ ((Int.fmod ((Int.ofNat i_1)) (5))) ∧
  ((Int.fmod ((Int.ofNat i_1)) (5))) < 5 ∧
  MxxRuntime.gadgetDecomposeRuns backend 4096 25 w_135_0 w_136_0 ∧
  MxxRuntime.compactCenteredRebaseRuns 2048 w_136_0 w_137_0 ∧
  (5500) ≠ 0 ∧
  (5500) ≠ 0 ∧
  (5) ≠ 0 ∧
  (25) ≠ 0 ∧
  (5500) ≠ 0 ∧
  (5) ≠ 0 ∧
  (5500) ≠ 0 ∧
  (5) ≠ 0 ∧
  (25) ≠ 0 ∧
  (44000) ≠ 0 ∧
  (5500) ≠ 0

abbrev parallel_parallel_generatedRoot_100_197.constraints_9 (backend : MxxRuntime.BackendContext) (hashModel : MxxRuntime.HashModel) (params : Params) (i_0 : Nat) (i_1 : Nat) (w_5_0 : ByteArray) (w_40_0 : Fin 35200 → Int) (w_41_0 : Int) (w_59_0 : ByteArray) (w_91_0 : Fin 17600 → mxxMat1) (w_94_0 : Fin 17600 → mxxMat1) (w_111_0 : Fin 8 → mxxMat1) (w_112_0 : Fin 8 → mxxMat1) (w_113_0 : Fin 8 → mxxMat1) (w_114_0 : Fin 8 → mxxMat1) (w_116_0 : Fin 8 → mxxMat1) (w_117_0 : Fin 8 → mxxMat1) (w_118_0 : Fin 8 → mxxMat1) (w_119_0 : Fin 8 → mxxMat1) (w_38_0 : mxxMat1) (w_39_0 : mxxMat1) (w_80_0 : mxxMat1) (w_80_1 : mxxMat1) (w_80_2 : mxxMat1) (w_80_3 : mxxMat1) (w_105_1 : mxxMat2) (w_106_0 : mxxMat1) (w_107_0 : mxxMat1) (w_108_0 : mxxMat1) (w_109_0 : mxxMat1) (w_110_0 : mxxMat1) (w_110_1 : mxxMat1) (w_110_2 : mxxMat1) (w_110_3 : mxxMat1) (w_115_0 : mxxMat1) (w_115_1 : mxxMat1) (w_115_2 : mxxMat1) (w_115_3 : mxxMat1) (w_120_0 : mxxMat1) (w_120_1 : mxxMat1) (w_120_2 : mxxMat1) (w_120_3 : mxxMat1) : Prop :=
  25 < 50 ∧
  50 ≤ 50 ∧
  MxxRuntime.sliceMatrix w_105_1 0 1 25 50 w_109_0 ∧
  0 ≤ (1) ∧
  MxxIR.IterRuns (fun (i : Nat) (current next : mxxMat1 × mxxMat1 × mxxMat1 × mxxMat1 × Unit) => scope_1305 backend hashModel params i_0 i_1 i (current.1, (current.2.1, (current.2.2.1, (current.2.2.2.1, (w_5_0, (w_40_0, (w_41_0, (w_80_0, (w_80_1, (w_80_2, (w_80_3, (w_59_0, (w_91_0, (w_94_0, ())))))))))))))) next) (Int.toNat (1)) (w_106_0, (w_107_0, (w_108_0, (w_109_0, ())))) (w_110_0, (w_110_1, (w_110_2, (w_110_3, ())))) ∧
  0 ≤ (8) ∧
  MxxIR.IterRuns (fun (i : Nat) (current next : mxxMat1 × mxxMat1 × mxxMat1 × mxxMat1 × Unit) => scope_1306 backend hashModel params i_0 i_1 i (current.1, (current.2.1, (current.2.2.1, (current.2.2.2.1, (w_5_0, (w_110_0, (w_111_0, (w_112_0, (w_110_1, (w_113_0, (w_114_0, (w_110_2, (w_110_3, ()))))))))))))) next) (Int.toNat (8)) (w_39_0, (w_39_0, (w_39_0, (w_39_0, ())))) (w_115_0, (w_115_1, (w_115_2, (w_115_3, ())))) ∧
  0 ≤ (8) ∧
  MxxIR.IterRuns (fun (i : Nat) (current next : mxxMat1 × mxxMat1 × mxxMat1 × mxxMat1 × Unit) => scope_1307 backend hashModel params i_0 i_1 i (current.1, (current.2.1, (current.2.2.1, (current.2.2.2.1, (w_5_0, (w_115_0, (w_116_0, (w_117_0, (w_115_1, (w_118_0, (w_119_0, (w_115_2, (w_115_3, ()))))))))))))) next) (Int.toNat (8)) (w_38_0, (w_38_0, (w_38_0, (w_38_0, ())))) (w_120_0, (w_120_1, (w_120_2, (w_120_3, ())))) ∧
  (1100) ≠ 0 ∧
  (1100) ≠ 0 ∧
  (5) ≠ 0 ∧
  (25) ≠ 0 ∧
  (1100) ≠ 0 ∧
  (5) ≠ 0 ∧
  (25) ≠ 0 ∧
  (8) ≠ 0 ∧
  (1100) ≠ 0 ∧
  (1100) ≠ 0 ∧
  (5) ≠ 0 ∧
  (25) ≠ 0 ∧
  (1100) ≠ 0 ∧
  (5) ≠ 0 ∧
  (25) ≠ 0 ∧
  (8) ≠ 0 ∧
  (1100) ≠ 0 ∧
  (1100) ≠ 0 ∧
  (5) ≠ 0 ∧
  (25) ≠ 0 ∧
  (1100) ≠ 0 ∧
  (5) ≠ 0 ∧
  (25) ≠ 0

abbrev parallel_parallel_generatedRoot_100_197.constraints_8 (backend : MxxRuntime.BackendContext) (hashModel : MxxRuntime.HashModel) (params : Params) (i_0 : Nat) (i_1 : Nat) (w_59_0 : ByteArray) (w_89_0 : mxxMat1) (w_90_0 : mxxMat1) (w_93_0 : mxxMat1) (w_95_0 : mxxMat1) (w_96_0 : mxxMat1) (w_97_0 : mxxMat1) (w_98_0 : Fin 50 → mxxMat2) (w_98_1 : Fin 50 → mxxMat2) (w_99_0 : mxxMat2) (w_100_0 : mxxMat2) (w_101_0 : mxxMat2) (w_102_0 : mxxMat2) (w_103_0 : mxxMat2) (w_104_0 : mxxMat2) (w_105_0 : mxxMat2) (w_105_1 : mxxMat2) (w_106_0 : mxxMat1) (w_107_0 : mxxMat1) (w_108_0 : mxxMat1) : Prop :=
  (∀ i : Fin 50, scope_640 backend hashModel params i_0 i_1 i (w_89_0, (w_59_0, (w_90_0, (w_93_0, (w_95_0, (w_96_0, (w_97_0, ()))))))) ((w_98_0 i), ((w_98_1 i), ()))) ∧
  MxxRuntime.familyGetStatic w_98_0 (0) w_99_0 ∧
  MxxRuntime.familyGetStatic w_98_0 (1) w_100_0 ∧
  MxxRuntime.familyGetStatic w_98_1 (0) w_102_0 ∧
  MxxRuntime.familyGetStatic w_98_1 (1) w_103_0 ∧
  0 ≤ (48) ∧
  MxxIR.IterRuns (fun (i : Nat) (current next : mxxMat2 × mxxMat2 × Unit) => scope_1304 backend hashModel params i_0 i_1 i (current.1, (current.2.1, (w_98_0, (w_98_1, ())))) next) (Int.toNat (48)) (w_101_0, (w_104_0, ())) (w_105_0, (w_105_1, ())) ∧
  0 ≤ 0 ∧
  0 < 1 ∧
  1 ≤ 1 ∧
  0 ≤ 0 ∧
  0 < 25 ∧
  25 ≤ 50 ∧
  MxxRuntime.sliceMatrix w_105_0 0 1 0 25 w_106_0 ∧
  0 ≤ 0 ∧
  0 < 1 ∧
  1 ≤ 1 ∧
  0 ≤ 25 ∧
  25 < 50 ∧
  50 ≤ 50 ∧
  MxxRuntime.sliceMatrix w_105_0 0 1 25 50 w_107_0 ∧
  0 ≤ 0 ∧
  0 < 1 ∧
  1 ≤ 1 ∧
  0 ≤ 0 ∧
  0 < 25 ∧
  25 ≤ 50 ∧
  MxxRuntime.sliceMatrix w_105_1 0 1 0 25 w_108_0 ∧
  0 ≤ 0 ∧
  0 < 1 ∧
  1 ≤ 1 ∧
  0 ≤ 25

abbrev parallel_parallel_generatedRoot_100_197.constraints_7 (w_91_0 : Fin 17600 → mxxMat1) (w_94_0 : Fin 17600 → mxxMat1) (w_88_1 : mxxMat2) (w_92_0 : Int) (w_93_0 : mxxMat1) (w_95_0 : mxxMat1) (w_96_0 : mxxMat1) (w_97_0 : mxxMat1) : Prop :=
  (5) ≠ 0 ∧
  (25) ≠ 0 ∧
  (8800) ≠ 0 ∧
  (1100) ≠ 0 ∧
  (1100) ≠ 0 ∧
  (5) ≠ 0 ∧
  (25) ≠ 0 ∧
  (1100) ≠ 0 ∧
  (5) ≠ 0 ∧
  (25) ≠ 0 ∧
  (8800) ≠ 0 ∧
  0 ≤ w_92_0 ∧
  w_92_0 < 17600 ∧
  MxxRuntime.familyGetDynamic w_91_0 w_92_0 w_93_0 ∧
  0 ≤ w_92_0 ∧
  w_92_0 < 17600 ∧
  MxxRuntime.familyGetDynamic w_94_0 w_92_0 w_95_0 ∧
  0 ≤ 0 ∧
  0 < 1 ∧
  1 ≤ 1 ∧
  0 ≤ 0 ∧
  0 < 25 ∧
  25 ≤ 50 ∧
  MxxRuntime.sliceMatrix w_88_1 0 1 0 25 w_96_0 ∧
  0 ≤ 0 ∧
  0 < 1 ∧
  1 ≤ 1 ∧
  0 ≤ 25 ∧
  25 < 50 ∧
  50 ≤ 50 ∧
  MxxRuntime.sliceMatrix w_88_1 0 1 25 50 w_97_0 ∧
  (50) = 50

abbrev parallel_parallel_generatedRoot_100_197.constraints_6 (backend : MxxRuntime.BackendContext) (hashModel : MxxRuntime.HashModel) (params : Params) (i_0 : Nat) (i_1 : Nat) (w_5_0 : ByteArray) (w_45_0 : Fin 35200 → Int) (w_46_0 : Int) (w_59_0 : ByteArray) (w_61_0 : Fin 17600 → mxxMat1) (w_64_0 : Fin 17600 → mxxMat1) (w_44_0 : Int) (w_75_1 : mxxMat2) (w_76_0 : mxxMat1) (w_77_0 : mxxMat1) (w_78_0 : mxxMat1) (w_79_0 : mxxMat1) (w_80_0 : mxxMat1) (w_80_1 : mxxMat1) (w_80_2 : mxxMat1) (w_80_3 : mxxMat1) (w_81_0 : Fin 50 → mxxMat2) (w_81_1 : Fin 50 → mxxMat2) (w_82_0 : mxxMat2) (w_83_0 : mxxMat2) (w_84_0 : mxxMat2) (w_85_0 : mxxMat2) (w_86_0 : mxxMat2) (w_87_0 : mxxMat2) (w_88_0 : mxxMat2) (w_88_1 : mxxMat2) (w_89_0 : mxxMat1) (w_90_0 : mxxMat1) : Prop :=
  25 < 50 ∧
  50 ≤ 50 ∧
  MxxRuntime.sliceMatrix w_75_1 0 1 25 50 w_79_0 ∧
  0 ≤ (1) ∧
  MxxIR.IterRuns (fun (i : Nat) (current next : mxxMat1 × mxxMat1 × mxxMat1 × mxxMat1 × Unit) => scope_1302 backend hashModel params i_0 i_1 i (current.1, (current.2.1, (current.2.2.1, (current.2.2.2.1, (w_5_0, (w_45_0, (w_46_0, (w_59_0, (w_61_0, (w_64_0, ())))))))))) next) (Int.toNat (1)) (w_76_0, (w_77_0, (w_78_0, (w_79_0, ())))) (w_80_0, (w_80_1, (w_80_2, (w_80_3, ())))) ∧
  (50) = 50 ∧
  (∀ i : Fin 50, scope_639 backend hashModel params i_0 i_1 i (w_5_0, (w_44_0, (w_80_0, (w_80_1, (w_80_2, (w_80_3, ())))))) ((w_81_0 i), ((w_81_1 i), ()))) ∧
  MxxRuntime.familyGetStatic w_81_0 (0) w_82_0 ∧
  MxxRuntime.familyGetStatic w_81_0 (1) w_83_0 ∧
  MxxRuntime.familyGetStatic w_81_1 (0) w_85_0 ∧
  MxxRuntime.familyGetStatic w_81_1 (1) w_86_0 ∧
  0 ≤ (48) ∧
  MxxIR.IterRuns (fun (i : Nat) (current next : mxxMat2 × mxxMat2 × Unit) => scope_1303 backend hashModel params i_0 i_1 i (current.1, (current.2.1, (w_81_0, (w_81_1, ())))) next) (Int.toNat (48)) (w_84_0, (w_87_0, ())) (w_88_0, (w_88_1, ())) ∧
  0 ≤ 0 ∧
  0 < 1 ∧
  1 ≤ 1 ∧
  0 ≤ 0 ∧
  0 < 25 ∧
  25 ≤ 50 ∧
  MxxRuntime.sliceMatrix w_88_0 0 1 0 25 w_89_0 ∧
  0 ≤ 0 ∧
  0 < 1 ∧
  1 ≤ 1 ∧
  0 ≤ 25 ∧
  25 < 50 ∧
  50 ≤ 50 ∧
  MxxRuntime.sliceMatrix w_88_0 0 1 25 50 w_90_0 ∧
  (1100) ≠ 0 ∧
  (1100) ≠ 0 ∧
  (5) ≠ 0 ∧
  (25) ≠ 0 ∧
  (1100) ≠ 0

abbrev parallel_parallel_generatedRoot_100_197.constraints_5 (backend : MxxRuntime.BackendContext) (hashModel : MxxRuntime.HashModel) (params : Params) (i_0 : Nat) (i_1 : Nat) (w_59_0 : ByteArray) (w_58_0 : mxxMat1) (w_60_0 : mxxMat1) (w_63_0 : mxxMat1) (w_65_0 : mxxMat1) (w_66_0 : mxxMat1) (w_67_0 : mxxMat1) (w_68_0 : Fin 50 → mxxMat2) (w_68_1 : Fin 50 → mxxMat2) (w_69_0 : mxxMat2) (w_70_0 : mxxMat2) (w_71_0 : mxxMat2) (w_72_0 : mxxMat2) (w_73_0 : mxxMat2) (w_74_0 : mxxMat2) (w_75_0 : mxxMat2) (w_75_1 : mxxMat2) (w_76_0 : mxxMat1) (w_77_0 : mxxMat1) (w_78_0 : mxxMat1) : Prop :=
  (∀ i : Fin 50, scope_638 backend hashModel params i_0 i_1 i (w_58_0, (w_59_0, (w_60_0, (w_63_0, (w_65_0, (w_66_0, (w_67_0, ()))))))) ((w_68_0 i), ((w_68_1 i), ()))) ∧
  MxxRuntime.familyGetStatic w_68_0 (0) w_69_0 ∧
  MxxRuntime.familyGetStatic w_68_0 (1) w_70_0 ∧
  MxxRuntime.familyGetStatic w_68_1 (0) w_72_0 ∧
  MxxRuntime.familyGetStatic w_68_1 (1) w_73_0 ∧
  0 ≤ (48) ∧
  MxxIR.IterRuns (fun (i : Nat) (current next : mxxMat2 × mxxMat2 × Unit) => scope_1301 backend hashModel params i_0 i_1 i (current.1, (current.2.1, (w_68_0, (w_68_1, ())))) next) (Int.toNat (48)) (w_71_0, (w_74_0, ())) (w_75_0, (w_75_1, ())) ∧
  0 ≤ 0 ∧
  0 < 1 ∧
  1 ≤ 1 ∧
  0 ≤ 0 ∧
  0 < 25 ∧
  25 ≤ 50 ∧
  MxxRuntime.sliceMatrix w_75_0 0 1 0 25 w_76_0 ∧
  0 ≤ 0 ∧
  0 < 1 ∧
  1 ≤ 1 ∧
  0 ≤ 25 ∧
  25 < 50 ∧
  50 ≤ 50 ∧
  MxxRuntime.sliceMatrix w_75_0 0 1 25 50 w_77_0 ∧
  0 ≤ 0 ∧
  0 < 1 ∧
  1 ≤ 1 ∧
  0 ≤ 0 ∧
  0 < 25 ∧
  25 ≤ 50 ∧
  MxxRuntime.sliceMatrix w_75_1 0 1 0 25 w_78_0 ∧
  0 ≤ 0 ∧
  0 < 1 ∧
  1 ≤ 1 ∧
  0 ≤ 25

abbrev parallel_parallel_generatedRoot_100_197.constraints_4 (w_61_0 : Fin 17600 → mxxMat1) (w_64_0 : Fin 17600 → mxxMat1) (w_57_1 : mxxMat2) (w_62_0 : Int) (w_63_0 : mxxMat1) (w_65_0 : mxxMat1) (w_66_0 : mxxMat1) (w_67_0 : mxxMat1) : Prop :=
  (5) ≠ 0 ∧
  (25) ≠ 0 ∧
  (8800) ≠ 0 ∧
  (1100) ≠ 0 ∧
  (1100) ≠ 0 ∧
  (5) ≠ 0 ∧
  (25) ≠ 0 ∧
  (1100) ≠ 0 ∧
  (5) ≠ 0 ∧
  (25) ≠ 0 ∧
  (8800) ≠ 0 ∧
  0 ≤ w_62_0 ∧
  w_62_0 < 17600 ∧
  MxxRuntime.familyGetDynamic w_61_0 w_62_0 w_63_0 ∧
  0 ≤ w_62_0 ∧
  w_62_0 < 17600 ∧
  MxxRuntime.familyGetDynamic w_64_0 w_62_0 w_65_0 ∧
  0 ≤ 0 ∧
  0 < 1 ∧
  1 ≤ 1 ∧
  0 ≤ 0 ∧
  0 < 25 ∧
  25 ≤ 50 ∧
  MxxRuntime.sliceMatrix w_57_1 0 1 0 25 w_66_0 ∧
  0 ≤ 0 ∧
  0 < 1 ∧
  1 ≤ 1 ∧
  0 ≤ 25 ∧
  25 < 50 ∧
  50 ≤ 50 ∧
  MxxRuntime.sliceMatrix w_57_1 0 1 25 50 w_67_0 ∧
  (50) = 50

abbrev parallel_parallel_generatedRoot_100_197.constraints_3 (backend : MxxRuntime.BackendContext) (hashModel : MxxRuntime.HashModel) (params : Params) (i_0 : Nat) (i_1 : Nat) (w_5_0 : ByteArray) (w_45_0 : Fin 35200 → Int) (w_48_0 : Int) (w_49_0 : Int) (w_50_0 : Fin 50 → mxxMat2) (w_50_1 : Fin 50 → mxxMat2) (w_51_0 : mxxMat2) (w_52_0 : mxxMat2) (w_53_0 : mxxMat2) (w_54_0 : mxxMat2) (w_55_0 : mxxMat2) (w_56_0 : mxxMat2) (w_57_0 : mxxMat2) (w_57_1 : mxxMat2) (w_58_0 : mxxMat1) (w_60_0 : mxxMat1) : Prop :=
  (25) ≠ 0 ∧
  (8800) ≠ 0 ∧
  0 ≤ w_48_0 ∧
  w_48_0 < 35200 ∧
  MxxRuntime.familyGetDynamic w_45_0 w_48_0 w_49_0 ∧
  (50) = 50 ∧
  (∀ i : Fin 50, scope_637 backend hashModel params i_0 i_1 i (w_5_0, (w_49_0, ())) ((w_50_0 i), ((w_50_1 i), ()))) ∧
  MxxRuntime.familyGetStatic w_50_0 (0) w_51_0 ∧
  MxxRuntime.familyGetStatic w_50_0 (1) w_52_0 ∧
  MxxRuntime.familyGetStatic w_50_1 (0) w_54_0 ∧
  MxxRuntime.familyGetStatic w_50_1 (1) w_55_0 ∧
  0 ≤ (48) ∧
  MxxIR.IterRuns (fun (i : Nat) (current next : mxxMat2 × mxxMat2 × Unit) => scope_1300 backend hashModel params i_0 i_1 i (current.1, (current.2.1, (w_50_0, (w_50_1, ())))) next) (Int.toNat (48)) (w_53_0, (w_56_0, ())) (w_57_0, (w_57_1, ())) ∧
  0 ≤ 0 ∧
  0 < 1 ∧
  1 ≤ 1 ∧
  0 ≤ 0 ∧
  0 < 25 ∧
  25 ≤ 50 ∧
  MxxRuntime.sliceMatrix w_57_0 0 1 0 25 w_58_0 ∧
  0 ≤ 0 ∧
  0 < 1 ∧
  1 ≤ 1 ∧
  0 ≤ 25 ∧
  25 < 50 ∧
  50 ≤ 50 ∧
  MxxRuntime.sliceMatrix w_57_0 0 1 25 50 w_60_0 ∧
  (1100) ≠ 0 ∧
  (1100) ≠ 0 ∧
  (5) ≠ 0 ∧
  (25) ≠ 0 ∧
  (1100) ≠ 0

abbrev parallel_parallel_generatedRoot_100_197.constraints_2 (w_40_0 : Fin 35200 → Int) (w_43_0 : Int) (w_44_0 : Int) : Prop :=
  (1100) ≠ 0 ∧
  (5) ≠ 0 ∧
  (25) ≠ 0 ∧
  (1100) ≠ 0 ∧
  (5) ≠ 0 ∧
  (25) ≠ 0 ∧
  (8800) ≠ 0 ∧
  (1100) ≠ 0 ∧
  (1100) ≠ 0 ∧
  (5) ≠ 0 ∧
  (25) ≠ 0 ∧
  (1100) ≠ 0 ∧
  (5) ≠ 0 ∧
  (25) ≠ 0 ∧
  (8800) ≠ 0 ∧
  0 ≤ w_43_0 ∧
  w_43_0 < 35200 ∧
  MxxRuntime.familyGetDynamic w_40_0 w_43_0 w_44_0 ∧
  (1100) ≠ 0 ∧
  (1100) ≠ 0 ∧
  (5) ≠ 0 ∧
  (25) ≠ 0 ∧
  (1100) ≠ 0 ∧
  (5) ≠ 0 ∧
  (25) ≠ 0 ∧
  (8800) ≠ 0 ∧
  (1100) ≠ 0 ∧
  (1100) ≠ 0 ∧
  (5) ≠ 0 ∧
  (25) ≠ 0 ∧
  (1100) ≠ 0 ∧
  (5) ≠ 0

abbrev parallel_parallel_generatedRoot_100_197.constraints_1 (backend : MxxRuntime.BackendContext) (i_1 : Nat) (w_11_0 : mxxMat8) (w_12_0 : mxxMat10) (w_13_0 : mxxMat10) (w_16_0 : Int) (w_18_0 : Int) (w_24_0 : Int) (w_25_0 : Int) (w_26_0 : mxxMat1) (w_27_0 : mxxMat1) (w_28_0 : mxxMat1) (w_29_0 : mxxMat1) (w_30_0 : mxxMat1) (w_32_0 : mxxMat1) (w_33_0 : mxxMat3) (w_34_0 : mxxMat4) (w_35_0 : mxxMat4) : Prop :=
  MxxRuntime.gadgetDecomposeRuns backend 4096 25 w_11_0 w_12_0 ∧
  MxxRuntime.compactCenteredRebaseRuns 2048 w_12_0 w_13_0 ∧
  w_16_0 ≠ 0 ∧
  w_18_0 ≠ 0 ∧
  w_24_0 ≠ 0 ∧
  0 ≤ w_25_0 ∧
  w_25_0 < 2 ∧
  2 = 2 ∧
  MxxRuntime.select w_25_0 [w_26_0, w_26_0] w_27_0 ∧
  MxxRuntime.gadgetMatrixRuns backend 4096 25 w_28_0 ∧
  MxxRuntime.centeredRebaseRuns w_28_0 w_29_0 ∧
  MxxRuntime.modulusReduceRuns w_29_0 w_30_0 ∧
  (5) ≠ 0 ∧
  0 ≤ ((Int.fmod ((Int.ofNat i_1)) (5))) ∧
  ((Int.fmod ((Int.ofNat i_1)) (5))) < 5 ∧
  (5) ≠ 0 ∧
  0 ≤ ((Int.fmod ((Int.ofNat i_1)) (5))) ∧
  ((Int.fmod ((Int.ofNat i_1)) (5))) < 5 ∧
  0 ≤ 0 ∧
  0 < 1 ∧
  1 ≤ 1 ∧
  (5) ≠ 0 ∧
  (25) ≠ 0 ∧
  (5) ≠ 0 ∧
  (25) ≠ 0 ∧
  0 ≤ (Int.fmod ((Int.fdiv ((Int.ofNat i_1)) (5))) (25)) ∧
  (Int.fmod ((Int.fdiv ((Int.ofNat i_1)) (5))) (25)) < (1 + (Int.fmod ((Int.fdiv ((Int.ofNat i_1)) (5))) (25))) ∧
  (1 + (Int.fmod ((Int.fdiv ((Int.ofNat i_1)) (5))) (25))) ≤ 25 ∧
  MxxRuntime.sliceMatrix w_32_0 0 1 (Int.fmod ((Int.fdiv ((Int.ofNat i_1)) (5))) (25)) (1 + (Int.fmod ((Int.fdiv ((Int.ofNat i_1)) (5))) (25))) w_33_0 ∧
  MxxRuntime.gadgetDecomposeRuns backend 4096 25 w_33_0 w_34_0 ∧
  MxxRuntime.compactCenteredRebaseRuns 2048 w_34_0 w_35_0 ∧
  (1100) ≠ 0

abbrev parallel_parallel_generatedRoot_100_197.constraints_0 (hashModel : MxxRuntime.HashModel) (i_0 : Nat) (i_1 : Nat) (w_0_0 : Fin 1 → mxxMat0) (w_2_0 : Fin 1 → MxxRuntime.TrapdoorValue (mxxMat0) Unit) (w_4_0 : mxxMat1) (w_5_0 : ByteArray) (w_8_0 : mxxMat0) (w_1_0 : mxxMat0) (w_3_0 : MxxRuntime.TrapdoorValue (mxxMat0) Unit) (w_6_0 : mxxMat1) (w_7_0 : mxxMat2) (w_9_0 : mxxMat8) (w_10_0 : mxxMat8) : Prop :=
  MxxRuntime.familyGetStatic w_0_0 (0) w_1_0 ∧
  MxxRuntime.familyGetStatic w_2_0 (0) w_3_0 ∧
  (2) ≠ 0 ∧
  MxxRuntime.hashSample (hashModel) ([114, 110, 115, 45, 98, 103, 103, 47, 114, 111, 111, 116, 45, 105, 110, 112, 117, 116, 47, 100, 105, 111, 50, 47, 108, 97, 98, 101, 108, 45, 48]) ([.bytes [109, 101, 109, 98, 101, 114], .integer (1), .bytes [100, 111, 109, 97, 105, 110], .u64Le ((Int.fdiv ((Int.ofNat i_0)) (2))), .bytes [99, 111, 109, 112, 111, 110, 101, 110, 116], .u64Le (1)]) (w_5_0) w_6_0 ∧
  MxxRuntime.concatColumns w_4_0 w_6_0 w_7_0 ∧
  0 ≤ 0 ∧
  0 < 2 ∧
  2 ≤ 2 ∧
  (5) ≠ 0 ∧
  (25) ≠ 0 ∧
  (2) ≠ 0 ∧
  (5) ≠ 0 ∧
  (25) ≠ 0 ∧
  (5) ≠ 0 ∧
  (25) ≠ 0 ∧
  (2) ≠ 0 ∧
  (5) ≠ 0 ∧
  (25) ≠ 0 ∧
  (2) ≠ 0 ∧
  (5) ≠ 0 ∧
  (25) ≠ 0 ∧
  (5) ≠ 0 ∧
  (25) ≠ 0 ∧
  (2) ≠ 0 ∧
  0 ≤ (((50 * (Int.fdiv ((Int.fdiv ((Int.fdiv ((Int.ofNat i_1)) (5))) (25))) (2))) + (Int.fmod ((Int.fdiv ((Int.ofNat i_1)) (5))) (25))) + (25 * (Int.fmod ((Int.fdiv ((Int.fdiv ((Int.ofNat i_1)) (5))) (25))) (2)))) ∧
  (((50 * (Int.fdiv ((Int.fdiv ((Int.fdiv ((Int.ofNat i_1)) (5))) (25))) (2))) + (Int.fmod ((Int.fdiv ((Int.ofNat i_1)) (5))) (25))) + (25 * (Int.fmod ((Int.fdiv ((Int.fdiv ((Int.ofNat i_1)) (5))) (25))) (2)))) < (((1 + (50 * (Int.fdiv ((Int.fdiv ((Int.fdiv ((Int.ofNat i_1)) (5))) (25))) (2)))) + (Int.fmod ((Int.fdiv ((Int.ofNat i_1)) (5))) (25))) + (25 * (Int.fmod ((Int.fdiv ((Int.fdiv ((Int.ofNat i_1)) (5))) (25))) (2)))) ∧
  (((1 + (50 * (Int.fdiv ((Int.fdiv ((Int.fdiv ((Int.ofNat i_1)) (5))) (25))) (2)))) + (Int.fmod ((Int.fdiv ((Int.ofNat i_1)) (5))) (25))) + (25 * (Int.fmod ((Int.fdiv ((Int.fdiv ((Int.ofNat i_1)) (5))) (25))) (2)))) ≤ 54 ∧
  MxxRuntime.sliceMatrix w_8_0 0 2 (((50 * (Int.fdiv ((Int.fdiv ((Int.fdiv ((Int.ofNat i_1)) (5))) (25))) (2))) + (Int.fmod ((Int.fdiv ((Int.ofNat i_1)) (5))) (25))) + (25 * (Int.fmod ((Int.fdiv ((Int.fdiv ((Int.ofNat i_1)) (5))) (25))) (2)))) (((1 + (50 * (Int.fdiv ((Int.fdiv ((Int.fdiv ((Int.ofNat i_1)) (5))) (25))) (2)))) + (Int.fmod ((Int.fdiv ((Int.ofNat i_1)) (5))) (25))) + (25 * (Int.fmod ((Int.fdiv ((Int.fdiv ((Int.ofNat i_1)) (5))) (25))) (2)))) w_9_0 ∧
  MxxRuntime.modulusReduceRuns w_9_0 w_10_0 ∧
  (5) ≠ 0 ∧
  0 ≤ ((Int.fmod ((Int.ofNat i_1)) (5))) ∧
  ((Int.fmod ((Int.ofNat i_1)) (5))) < 5

abbrev parallel_parallel_generatedRoot_100_197.body (backend : MxxRuntime.BackendContext) (hashModel : MxxRuntime.HashModel) (params : Params) (i_0 : Nat) (i_1 : Nat) (inputs : (parallel_parallel_generatedRoot_100_197.InputType)) (outputs : mxxMat7) (witness : parallel_parallel_generatedRoot_100_197.Witness) : Prop :=
  let _params := params
  let _backend := backend
  let w_0_0 : Fin 1 → mxxMat0 := inputs.1
  let w_2_0 : Fin 1 → MxxRuntime.TrapdoorValue (mxxMat0) Unit := inputs.2.1
  let w_4_0 : mxxMat1 := inputs.2.2.1
  let w_5_0 : ByteArray := inputs.2.2.2.1
  let w_8_0 : mxxMat0 := inputs.2.2.2.2.1
  let w_40_0 : Fin 35200 → Int := inputs.2.2.2.2.2.1
  let w_41_0 : Int := inputs.2.2.2.2.2.2.1
  let w_45_0 : Fin 35200 → Int := inputs.2.2.2.2.2.2.2.1
  let w_46_0 : Int := inputs.2.2.2.2.2.2.2.2.1
  let w_59_0 : ByteArray := inputs.2.2.2.2.2.2.2.2.2.1
  let w_61_0 : Fin 17600 → mxxMat1 := inputs.2.2.2.2.2.2.2.2.2.2.1
  let w_64_0 : Fin 17600 → mxxMat1 := inputs.2.2.2.2.2.2.2.2.2.2.2.1
  let w_91_0 : Fin 17600 → mxxMat1 := inputs.2.2.2.2.2.2.2.2.2.2.2.2.1
  let w_94_0 : Fin 17600 → mxxMat1 := inputs.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  let w_111_0 : Fin 8 → mxxMat1 := inputs.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  let w_112_0 : Fin 8 → mxxMat1 := inputs.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  let w_113_0 : Fin 8 → mxxMat1 := inputs.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  let w_114_0 : Fin 8 → mxxMat1 := inputs.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  let w_116_0 : Fin 8 → mxxMat1 := inputs.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  let w_117_0 : Fin 8 → mxxMat1 := inputs.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  let w_118_0 : Fin 8 → mxxMat1 := inputs.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  let w_119_0 : Fin 8 → mxxMat1 := inputs.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  let w_141_0 : Fin 176000 → Int := inputs.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  let w_142_0 : Int := inputs.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  let w_146_0 : Fin 176000 → Int := inputs.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  let w_147_0 : Int := inputs.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  let w_161_0 : Fin 88000 → mxxMat1 := inputs.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  let w_164_0 : Fin 88000 → mxxMat1 := inputs.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  let w_191_0 : Fin 88000 → mxxMat1 := inputs.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  let w_194_0 : Fin 88000 → mxxMat1 := inputs.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  let w_211_0 : Fin 8 → mxxMat1 := inputs.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  let w_212_0 : Fin 8 → mxxMat1 := inputs.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  let w_213_0 : Fin 8 → mxxMat1 := inputs.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  let w_214_0 : Fin 8 → mxxMat1 := inputs.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  let w_232_0 : mxxMat1 := inputs.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  let w_1_0 := witness.w_1_0
  let w_3_0 := witness.w_3_0
  let w_6_0 := witness.w_6_0
  let w_7_0 := witness.w_7_0
  let w_9_0 := witness.w_9_0
  let w_10_0 := witness.w_10_0
  let w_11_0 : mxxMat8 := MxxRuntime.matrixScale ((MxxIR.selectInt ((Int.fmod ((Int.ofNat i_1)) (5))) [(1606938044254428791916078459060479968194539524630727034176641), (1606938044254565807694577896670997561277593686540426466090209), (1606938044254771331362327096896778694705812889646799470123121), (1606938044255228050623992174508164557277769211170177223088561), (1606938044255707605848740785410594412685698358681526360823809)])) w_10_0
  let w_12_0 := witness.w_12_0
  let w_13_0 := witness.w_13_0
  let w_14_0 : mxxMat3 := MxxRuntime.matrixMul w_7_0 w_13_0
  let w_15_0 : Int := (Int.ofNat i_1)
  let w_16_0 : Int := 5
  let w_17_0 : Int := (w_15_0 / w_16_0)
  let w_18_0 : Int := 25
  let w_19_0 : Int := (w_17_0 / w_18_0)
  let w_20_0 : Int := 40
  let w_21_0 : Int := (w_19_0 + w_20_0)
  let w_22_0 : Int := 40
  let w_23_0 : Int := (w_21_0 - w_22_0)
  let w_24_0 : Int := 2
  let w_25_0 : Int := (w_23_0 % w_24_0)
  let w_26_0 : mxxMat1 := (0 : mxxMat1)
  let w_27_0 := witness.w_27_0
  let w_28_0 := witness.w_28_0
  let w_29_0 := witness.w_29_0
  let w_30_0 := witness.w_30_0
  let w_31_0 : mxxMat1 := MxxRuntime.matrixScale ((MxxIR.selectInt ((Int.fmod ((Int.ofNat i_1)) (5))) [(11560550400), (1125894775373377), (7254835200), (1125871968844913), (157994188800)])) w_30_0
  let w_32_0 : mxxMat1 := MxxRuntime.matrixScale ((MxxIR.selectInt ((Int.fmod ((Int.ofNat i_1)) (5))) [(mxxNat7), (mxxNat8), (mxxNat9), (mxxNat10), (mxxNat11)])) w_31_0
  let w_33_0 := witness.w_33_0
  let w_34_0 := witness.w_34_0
  let w_35_0 := witness.w_35_0
  let w_36_0 : mxxMat3 := MxxRuntime.matrixMul w_27_0 w_35_0
  let w_37_0 : mxxMat3 := MxxRuntime.matrixSub w_14_0 w_36_0
  let w_38_0 : mxxMat1 := (0 : mxxMat1)
  let w_39_0 : mxxMat1 := (0 : mxxMat1)
  let w_42_0 : Int := ((2 * (Int.fdiv ((((1000 * (Int.fdiv (8800) (1100))) + ((25 * (Int.fdiv (8800) (1100))) * (Int.fdiv ((Int.fdiv ((Int.ofNat i_1)) (5))) (25)))) + ((Int.fdiv (8800) (1100)) * (Int.fmod ((Int.fdiv ((Int.ofNat i_1)) (5))) (25))))) (8800))) + (2 * (Int.fmod ((((1000 * (Int.fdiv (8800) (1100))) + ((25 * (Int.fdiv (8800) (1100))) * (Int.fdiv ((Int.fdiv ((Int.ofNat i_1)) (5))) (25)))) + ((Int.fdiv (8800) (1100)) * (Int.fmod ((Int.fdiv ((Int.ofNat i_1)) (5))) (25))))) (8800))))
  let w_43_0 : Int := (w_41_0 + w_42_0)
  let w_44_0 := witness.w_44_0
  let w_47_0 : Int := ((2 * (Int.fdiv ((((1000 * (Int.fdiv (8800) (1100))) + ((25 * (Int.fdiv (8800) (1100))) * (Int.fdiv ((Int.fdiv ((Int.ofNat i_1)) (5))) (25)))) + ((Int.fdiv (8800) (1100)) * (Int.fmod ((Int.fdiv ((Int.ofNat i_1)) (5))) (25))))) (8800))) + (2 * (Int.fmod ((((1000 * (Int.fdiv (8800) (1100))) + ((25 * (Int.fdiv (8800) (1100))) * (Int.fdiv ((Int.fdiv ((Int.ofNat i_1)) (5))) (25)))) + ((Int.fdiv (8800) (1100)) * (Int.fmod ((Int.fdiv ((Int.ofNat i_1)) (5))) (25))))) (8800))))
  let w_48_0 : Int := (w_46_0 + w_47_0)
  let w_49_0 := witness.w_49_0
  let w_50_0 := witness.w_50_0
  let w_50_1 := witness.w_50_1
  let w_51_0 := witness.w_51_0
  let w_52_0 := witness.w_52_0
  let w_53_0 : mxxMat2 := MxxRuntime.matrixAdd w_51_0 w_52_0
  let w_54_0 := witness.w_54_0
  let w_55_0 := witness.w_55_0
  let w_56_0 : mxxMat2 := MxxRuntime.matrixAdd w_54_0 w_55_0
  let w_57_0 := witness.w_57_0
  let w_57_1 := witness.w_57_1
  let w_58_0 := witness.w_58_0
  let w_60_0 := witness.w_60_0
  let w_62_0 : Int := ((2 * (Int.fdiv ((((1000 * (Int.fdiv (8800) (1100))) + ((25 * (Int.fdiv (8800) (1100))) * (Int.fdiv ((Int.fdiv ((Int.ofNat i_1)) (5))) (25)))) + ((Int.fdiv (8800) (1100)) * (Int.fmod ((Int.fdiv ((Int.ofNat i_1)) (5))) (25))))) (8800))) + (2 * (Int.fmod ((((1000 * (Int.fdiv (8800) (1100))) + ((25 * (Int.fdiv (8800) (1100))) * (Int.fdiv ((Int.fdiv ((Int.ofNat i_1)) (5))) (25)))) + ((Int.fdiv (8800) (1100)) * (Int.fmod ((Int.fdiv ((Int.ofNat i_1)) (5))) (25))))) (8800))))
  let w_63_0 := witness.w_63_0
  let w_65_0 := witness.w_65_0
  let w_66_0 := witness.w_66_0
  let w_67_0 := witness.w_67_0
  let w_68_0 := witness.w_68_0
  let w_68_1 := witness.w_68_1
  let w_69_0 := witness.w_69_0
  let w_70_0 := witness.w_70_0
  let w_71_0 : mxxMat2 := MxxRuntime.matrixAdd w_69_0 w_70_0
  let w_72_0 := witness.w_72_0
  let w_73_0 := witness.w_73_0
  let w_74_0 : mxxMat2 := MxxRuntime.matrixAdd w_72_0 w_73_0
  let w_75_0 := witness.w_75_0
  let w_75_1 := witness.w_75_1
  let w_76_0 := witness.w_76_0
  let w_77_0 := witness.w_77_0
  let w_78_0 := witness.w_78_0
  let w_79_0 := witness.w_79_0
  let w_80_0 := witness.w_80_0
  let w_80_1 := witness.w_80_1
  let w_80_2 := witness.w_80_2
  let w_80_3 := witness.w_80_3
  let w_81_0 := witness.w_81_0
  let w_81_1 := witness.w_81_1
  let w_82_0 := witness.w_82_0
  let w_83_0 := witness.w_83_0
  let w_84_0 : mxxMat2 := MxxRuntime.matrixAdd w_82_0 w_83_0
  let w_85_0 := witness.w_85_0
  let w_86_0 := witness.w_86_0
  let w_87_0 : mxxMat2 := MxxRuntime.matrixAdd w_85_0 w_86_0
  let w_88_0 := witness.w_88_0
  let w_88_1 := witness.w_88_1
  let w_89_0 := witness.w_89_0
  let w_90_0 := witness.w_90_0
  let w_92_0 : Int := ((2 * (Int.fdiv ((((1000 * (Int.fdiv (8800) (1100))) + ((25 * (Int.fdiv (8800) (1100))) * (Int.fdiv ((Int.fdiv ((Int.ofNat i_1)) (5))) (25)))) + ((Int.fdiv (8800) (1100)) * (Int.fmod ((Int.fdiv ((Int.ofNat i_1)) (5))) (25))))) (8800))) + (2 * (Int.fmod ((((1000 * (Int.fdiv (8800) (1100))) + ((25 * (Int.fdiv (8800) (1100))) * (Int.fdiv ((Int.fdiv ((Int.ofNat i_1)) (5))) (25)))) + ((Int.fdiv (8800) (1100)) * (Int.fmod ((Int.fdiv ((Int.ofNat i_1)) (5))) (25))))) (8800))))
  let w_93_0 := witness.w_93_0
  let w_95_0 := witness.w_95_0
  let w_96_0 := witness.w_96_0
  let w_97_0 := witness.w_97_0
  let w_98_0 := witness.w_98_0
  let w_98_1 := witness.w_98_1
  let w_99_0 := witness.w_99_0
  let w_100_0 := witness.w_100_0
  let w_101_0 : mxxMat2 := MxxRuntime.matrixAdd w_99_0 w_100_0
  let w_102_0 := witness.w_102_0
  let w_103_0 := witness.w_103_0
  let w_104_0 : mxxMat2 := MxxRuntime.matrixAdd w_102_0 w_103_0
  let w_105_0 := witness.w_105_0
  let w_105_1 := witness.w_105_1
  let w_106_0 := witness.w_106_0
  let w_107_0 := witness.w_107_0
  let w_108_0 := witness.w_108_0
  let w_109_0 := witness.w_109_0
  let w_110_0 := witness.w_110_0
  let w_110_1 := witness.w_110_1
  let w_110_2 := witness.w_110_2
  let w_110_3 := witness.w_110_3
  let w_115_0 := witness.w_115_0
  let w_115_1 := witness.w_115_1
  let w_115_2 := witness.w_115_2
  let w_115_3 := witness.w_115_3
  let w_120_0 := witness.w_120_0
  let w_120_1 := witness.w_120_1
  let w_120_2 := witness.w_120_2
  let w_120_3 := witness.w_120_3
  let w_121_0 : Int := (Int.fmod ((((1000 * (Int.fdiv (8800) (1100))) + ((25 * (Int.fdiv (8800) (1100))) * (Int.fdiv ((Int.fdiv ((Int.ofNat i_1)) (5))) (25)))) + ((Int.fdiv (8800) (1100)) * (Int.fmod ((Int.fdiv ((Int.ofNat i_1)) (5))) (25))))) (8))
  let w_122_0 : mxxMat1 := MxxRuntime.multiplyMonomial w_120_0 w_121_0
  let w_123_0 : Int := (Int.fmod ((((1000 * (Int.fdiv (8800) (1100))) + ((25 * (Int.fdiv (8800) (1100))) * (Int.fdiv ((Int.fdiv ((Int.ofNat i_1)) (5))) (25)))) + ((Int.fdiv (8800) (1100)) * (Int.fmod ((Int.fdiv ((Int.ofNat i_1)) (5))) (25))))) (8))
  let w_124_0 : mxxMat1 := MxxRuntime.multiplyMonomial w_120_1 w_123_0
  let w_125_0 : Int := (Int.fmod ((((1000 * (Int.fdiv (8800) (1100))) + ((25 * (Int.fdiv (8800) (1100))) * (Int.fdiv ((Int.fdiv ((Int.ofNat i_1)) (5))) (25)))) + ((Int.fdiv (8800) (1100)) * (Int.fmod ((Int.fdiv ((Int.ofNat i_1)) (5))) (25))))) (8))
  let w_126_0 : mxxMat1 := MxxRuntime.multiplyMonomial w_120_2 w_125_0
  let w_127_0 : Int := (Int.fmod ((((1000 * (Int.fdiv (8800) (1100))) + ((25 * (Int.fdiv (8800) (1100))) * (Int.fdiv ((Int.fdiv ((Int.ofNat i_1)) (5))) (25)))) + ((Int.fdiv (8800) (1100)) * (Int.fmod ((Int.fdiv ((Int.ofNat i_1)) (5))) (25))))) (8))
  let w_128_0 : mxxMat1 := MxxRuntime.multiplyMonomial w_120_3 w_127_0
  let w_129_0 := witness.w_129_0
  let w_129_1 := witness.w_129_1
  let w_129_2 := witness.w_129_2
  let w_129_3 := witness.w_129_3
  let w_130_0 := witness.w_130_0
  let w_131_0 := witness.w_131_0
  let w_132_0 := witness.w_132_0
  let w_133_0 := witness.w_133_0
  let w_134_0 : mxxMat1 := MxxRuntime.matrixMul w_129_1 w_133_0
  let w_135_0 : mxxMat3 := (MxxRuntime.matrixPolynomial [((MxxIR.selectInt ((Int.fmod ((Int.ofNat i_1)) (5))) [(1606938044254428791916078459060479968194539524630727034176641), (1606938044254565807694577896670997561277593686540426466090209), (1606938044254771331362327096896778694705812889646799470123121), (1606938044255228050623992174508164557277769211170177223088561), (1606938044255707605848740785410594412685698358681526360823809)]))] : mxxMat3)
  let w_136_0 := witness.w_136_0
  let w_137_0 := witness.w_137_0
  let w_138_0 : mxxMat3 := MxxRuntime.matrixMul w_134_0 w_137_0
  let w_139_0 : mxxMat3 := MxxRuntime.matrixAdd w_37_0 w_138_0
  let w_140_0 : mxxMat1 := (0 : mxxMat1)
  let w_143_0 : Int := ((2 * (Int.fdiv (((((5000 * (Int.fdiv (44000) (5500))) + ((125 * (Int.fdiv (44000) (5500))) * (Int.fdiv ((Int.fdiv ((Int.ofNat i_1)) (5))) (25)))) + ((25 * (Int.fdiv (44000) (5500))) * (Int.fmod ((Int.ofNat i_1)) (5)))) + ((Int.fdiv (44000) (5500)) * (Int.fmod ((Int.fdiv ((Int.ofNat i_1)) (5))) (25))))) (44000))) + (2 * (Int.fmod (((((5000 * (Int.fdiv (44000) (5500))) + ((125 * (Int.fdiv (44000) (5500))) * (Int.fdiv ((Int.fdiv ((Int.ofNat i_1)) (5))) (25)))) + ((25 * (Int.fdiv (44000) (5500))) * (Int.fmod ((Int.ofNat i_1)) (5)))) + ((Int.fdiv (44000) (5500)) * (Int.fmod ((Int.fdiv ((Int.ofNat i_1)) (5))) (25))))) (44000))))
  let w_144_0 : Int := (w_142_0 + w_143_0)
  let w_145_0 := witness.w_145_0
  let w_148_0 : Int := ((2 * (Int.fdiv (((((5000 * (Int.fdiv (44000) (5500))) + ((125 * (Int.fdiv (44000) (5500))) * (Int.fdiv ((Int.fdiv ((Int.ofNat i_1)) (5))) (25)))) + ((25 * (Int.fdiv (44000) (5500))) * (Int.fmod ((Int.ofNat i_1)) (5)))) + ((Int.fdiv (44000) (5500)) * (Int.fmod ((Int.fdiv ((Int.ofNat i_1)) (5))) (25))))) (44000))) + (2 * (Int.fmod (((((5000 * (Int.fdiv (44000) (5500))) + ((125 * (Int.fdiv (44000) (5500))) * (Int.fdiv ((Int.fdiv ((Int.ofNat i_1)) (5))) (25)))) + ((25 * (Int.fdiv (44000) (5500))) * (Int.fmod ((Int.ofNat i_1)) (5)))) + ((Int.fdiv (44000) (5500)) * (Int.fmod ((Int.fdiv ((Int.ofNat i_1)) (5))) (25))))) (44000))))
  let w_149_0 : Int := (w_147_0 + w_148_0)
  let w_150_0 := witness.w_150_0
  let w_151_0 := witness.w_151_0
  let w_151_1 := witness.w_151_1
  let w_152_0 := witness.w_152_0
  let w_153_0 := witness.w_153_0
  let w_154_0 : mxxMat2 := MxxRuntime.matrixAdd w_152_0 w_153_0
  let w_155_0 := witness.w_155_0
  let w_156_0 := witness.w_156_0
  let w_157_0 : mxxMat2 := MxxRuntime.matrixAdd w_155_0 w_156_0
  let w_158_0 := witness.w_158_0
  let w_158_1 := witness.w_158_1
  let w_159_0 := witness.w_159_0
  let w_160_0 := witness.w_160_0
  let w_162_0 : Int := ((2 * (Int.fdiv (((((5000 * (Int.fdiv (44000) (5500))) + ((125 * (Int.fdiv (44000) (5500))) * (Int.fdiv ((Int.fdiv ((Int.ofNat i_1)) (5))) (25)))) + ((25 * (Int.fdiv (44000) (5500))) * (Int.fmod ((Int.ofNat i_1)) (5)))) + ((Int.fdiv (44000) (5500)) * (Int.fmod ((Int.fdiv ((Int.ofNat i_1)) (5))) (25))))) (44000))) + (2 * (Int.fmod (((((5000 * (Int.fdiv (44000) (5500))) + ((125 * (Int.fdiv (44000) (5500))) * (Int.fdiv ((Int.fdiv ((Int.ofNat i_1)) (5))) (25)))) + ((25 * (Int.fdiv (44000) (5500))) * (Int.fmod ((Int.ofNat i_1)) (5)))) + ((Int.fdiv (44000) (5500)) * (Int.fmod ((Int.fdiv ((Int.ofNat i_1)) (5))) (25))))) (44000))))
  let w_163_0 := witness.w_163_0
  let w_165_0 := witness.w_165_0
  let w_166_0 := witness.w_166_0
  let w_167_0 := witness.w_167_0
  let w_168_0 := witness.w_168_0
  let w_168_1 := witness.w_168_1
  let w_169_0 := witness.w_169_0
  let w_170_0 := witness.w_170_0
  let w_171_0 : mxxMat2 := MxxRuntime.matrixAdd w_169_0 w_170_0
  let w_172_0 := witness.w_172_0
  let w_173_0 := witness.w_173_0
  let w_174_0 : mxxMat2 := MxxRuntime.matrixAdd w_172_0 w_173_0
  let w_175_0 := witness.w_175_0
  let w_175_1 := witness.w_175_1
  let w_176_0 := witness.w_176_0
  let w_177_0 := witness.w_177_0
  let w_178_0 := witness.w_178_0
  let w_179_0 := witness.w_179_0
  let w_180_0 := witness.w_180_0
  let w_180_1 := witness.w_180_1
  let w_180_2 := witness.w_180_2
  let w_180_3 := witness.w_180_3
  let w_181_0 := witness.w_181_0
  let w_181_1 := witness.w_181_1
  let w_182_0 := witness.w_182_0
  let w_183_0 := witness.w_183_0
  let w_184_0 : mxxMat2 := MxxRuntime.matrixAdd w_182_0 w_183_0
  let w_185_0 := witness.w_185_0
  let w_186_0 := witness.w_186_0
  let w_187_0 : mxxMat2 := MxxRuntime.matrixAdd w_185_0 w_186_0
  let w_188_0 := witness.w_188_0
  let w_188_1 := witness.w_188_1
  let w_189_0 := witness.w_189_0
  let w_190_0 := witness.w_190_0
  let w_192_0 : Int := ((2 * (Int.fdiv (((((5000 * (Int.fdiv (44000) (5500))) + ((125 * (Int.fdiv (44000) (5500))) * (Int.fdiv ((Int.fdiv ((Int.ofNat i_1)) (5))) (25)))) + ((25 * (Int.fdiv (44000) (5500))) * (Int.fmod ((Int.ofNat i_1)) (5)))) + ((Int.fdiv (44000) (5500)) * (Int.fmod ((Int.fdiv ((Int.ofNat i_1)) (5))) (25))))) (44000))) + (2 * (Int.fmod (((((5000 * (Int.fdiv (44000) (5500))) + ((125 * (Int.fdiv (44000) (5500))) * (Int.fdiv ((Int.fdiv ((Int.ofNat i_1)) (5))) (25)))) + ((25 * (Int.fdiv (44000) (5500))) * (Int.fmod ((Int.ofNat i_1)) (5)))) + ((Int.fdiv (44000) (5500)) * (Int.fmod ((Int.fdiv ((Int.ofNat i_1)) (5))) (25))))) (44000))))
  let w_193_0 := witness.w_193_0
  let w_195_0 := witness.w_195_0
  let w_196_0 := witness.w_196_0
  let w_197_0 := witness.w_197_0
  let w_198_0 := witness.w_198_0
  let w_198_1 := witness.w_198_1
  let w_199_0 := witness.w_199_0
  let w_200_0 := witness.w_200_0
  let w_201_0 : mxxMat2 := MxxRuntime.matrixAdd w_199_0 w_200_0
  let w_202_0 := witness.w_202_0
  let w_203_0 := witness.w_203_0
  let w_204_0 : mxxMat2 := MxxRuntime.matrixAdd w_202_0 w_203_0
  let w_205_0 := witness.w_205_0
  let w_205_1 := witness.w_205_1
  let w_206_0 := witness.w_206_0
  let w_207_0 := witness.w_207_0
  let w_208_0 := witness.w_208_0
  let w_209_0 := witness.w_209_0
  let w_210_0 := witness.w_210_0
  let w_210_1 := witness.w_210_1
  let w_210_2 := witness.w_210_2
  let w_210_3 := witness.w_210_3
  let w_215_0 := witness.w_215_0
  let w_215_1 := witness.w_215_1
  let w_215_2 := witness.w_215_2
  let w_215_3 := witness.w_215_3
  let w_216_0 : Int := (Int.fmod (((((5000 * (Int.fdiv (44000) (5500))) + ((125 * (Int.fdiv (44000) (5500))) * (Int.fdiv ((Int.fdiv ((Int.ofNat i_1)) (5))) (25)))) + ((25 * (Int.fdiv (44000) (5500))) * (Int.fmod ((Int.ofNat i_1)) (5)))) + ((Int.fdiv (44000) (5500)) * (Int.fmod ((Int.fdiv ((Int.ofNat i_1)) (5))) (25))))) (8))
  let w_217_0 : mxxMat1 := MxxRuntime.multiplyMonomial w_215_0 w_216_0
  let w_218_0 : Int := (Int.fmod (((((5000 * (Int.fdiv (44000) (5500))) + ((125 * (Int.fdiv (44000) (5500))) * (Int.fdiv ((Int.fdiv ((Int.ofNat i_1)) (5))) (25)))) + ((25 * (Int.fdiv (44000) (5500))) * (Int.fmod ((Int.ofNat i_1)) (5)))) + ((Int.fdiv (44000) (5500)) * (Int.fmod ((Int.fdiv ((Int.ofNat i_1)) (5))) (25))))) (8))
  let w_219_0 : mxxMat1 := MxxRuntime.multiplyMonomial w_215_1 w_218_0
  let w_220_0 : Int := (Int.fmod (((((5000 * (Int.fdiv (44000) (5500))) + ((125 * (Int.fdiv (44000) (5500))) * (Int.fdiv ((Int.fdiv ((Int.ofNat i_1)) (5))) (25)))) + ((25 * (Int.fdiv (44000) (5500))) * (Int.fmod ((Int.ofNat i_1)) (5)))) + ((Int.fdiv (44000) (5500)) * (Int.fmod ((Int.fdiv ((Int.ofNat i_1)) (5))) (25))))) (8))
  let w_221_0 : mxxMat1 := MxxRuntime.multiplyMonomial w_215_2 w_220_0
  let w_222_0 : Int := (Int.fmod (((((5000 * (Int.fdiv (44000) (5500))) + ((125 * (Int.fdiv (44000) (5500))) * (Int.fdiv ((Int.fdiv ((Int.ofNat i_1)) (5))) (25)))) + ((25 * (Int.fdiv (44000) (5500))) * (Int.fmod ((Int.ofNat i_1)) (5)))) + ((Int.fdiv (44000) (5500)) * (Int.fmod ((Int.fdiv ((Int.ofNat i_1)) (5))) (25))))) (8))
  let w_223_0 : mxxMat1 := MxxRuntime.multiplyMonomial w_215_3 w_222_0
  let w_224_0 := witness.w_224_0
  let w_224_1 := witness.w_224_1
  let w_224_2 := witness.w_224_2
  let w_224_3 := witness.w_224_3
  let w_225_0 : mxxMat3 := (MxxRuntime.liftInteger ((8) ^ (Int.toNat (0))) : mxxMat3)
  let w_226_0 : mxxMat3 := MxxRuntime.matrixScale (mxxNat1) w_225_0
  let w_227_0 := witness.w_227_0
  let w_228_0 := witness.w_228_0
  let w_229_0 := witness.w_229_0
  let w_230_0 : mxxMat3 := MxxRuntime.matrixMul w_224_1 w_229_0
  let w_231_0 : mxxMat3 := MxxRuntime.matrixAdd w_139_0 w_230_0
  let w_233_0 := witness.w_233_0
  let w_234_0 := witness.w_234_0
  let w_235_0 : mxxMat3 := MxxRuntime.matrixMul w_234_0 w_13_0
  let w_236_0 := witness.w_236_0
  let w_237_0 : mxxMat3 := MxxRuntime.matrixMul w_236_0 w_35_0
  let w_238_0 : mxxMat3 := MxxRuntime.matrixSub w_235_0 w_237_0
  let w_239_0 : mxxMat1 := MxxRuntime.matrixMul w_129_3 w_133_0
  let w_240_0 : mxxMat3 := MxxRuntime.matrixMul w_239_0 w_137_0
  let w_241_0 : mxxMat3 := MxxRuntime.matrixAdd w_238_0 w_240_0
  let w_242_0 : mxxMat3 := MxxRuntime.matrixMul w_224_3 w_229_0
  let w_243_0 : mxxMat3 := MxxRuntime.matrixAdd w_241_0 w_242_0
  let w_244_0 := witness.w_244_0
  let w_245_0 := witness.w_245_0
  parallel_parallel_generatedRoot_100_197.constraints_0 hashModel i_0 i_1 w_0_0 w_2_0 w_4_0 w_5_0 w_8_0 w_1_0 w_3_0 w_6_0 w_7_0 w_9_0 w_10_0 ∧
    parallel_parallel_generatedRoot_100_197.constraints_1 backend i_1 w_11_0 w_12_0 w_13_0 w_16_0 w_18_0 w_24_0 w_25_0 w_26_0 w_27_0 w_28_0 w_29_0 w_30_0 w_32_0 w_33_0 w_34_0 w_35_0 ∧
    parallel_parallel_generatedRoot_100_197.constraints_2 w_40_0 w_43_0 w_44_0 ∧
    parallel_parallel_generatedRoot_100_197.constraints_3 backend hashModel params i_0 i_1 w_5_0 w_45_0 w_48_0 w_49_0 w_50_0 w_50_1 w_51_0 w_52_0 w_53_0 w_54_0 w_55_0 w_56_0 w_57_0 w_57_1 w_58_0 w_60_0 ∧
    parallel_parallel_generatedRoot_100_197.constraints_4 w_61_0 w_64_0 w_57_1 w_62_0 w_63_0 w_65_0 w_66_0 w_67_0 ∧
    parallel_parallel_generatedRoot_100_197.constraints_5 backend hashModel params i_0 i_1 w_59_0 w_58_0 w_60_0 w_63_0 w_65_0 w_66_0 w_67_0 w_68_0 w_68_1 w_69_0 w_70_0 w_71_0 w_72_0 w_73_0 w_74_0 w_75_0 w_75_1 w_76_0 w_77_0 w_78_0 ∧
    parallel_parallel_generatedRoot_100_197.constraints_6 backend hashModel params i_0 i_1 w_5_0 w_45_0 w_46_0 w_59_0 w_61_0 w_64_0 w_44_0 w_75_1 w_76_0 w_77_0 w_78_0 w_79_0 w_80_0 w_80_1 w_80_2 w_80_3 w_81_0 w_81_1 w_82_0 w_83_0 w_84_0 w_85_0 w_86_0 w_87_0 w_88_0 w_88_1 w_89_0 w_90_0 ∧
    parallel_parallel_generatedRoot_100_197.constraints_7 w_91_0 w_94_0 w_88_1 w_92_0 w_93_0 w_95_0 w_96_0 w_97_0 ∧
    parallel_parallel_generatedRoot_100_197.constraints_8 backend hashModel params i_0 i_1 w_59_0 w_89_0 w_90_0 w_93_0 w_95_0 w_96_0 w_97_0 w_98_0 w_98_1 w_99_0 w_100_0 w_101_0 w_102_0 w_103_0 w_104_0 w_105_0 w_105_1 w_106_0 w_107_0 w_108_0 ∧
    parallel_parallel_generatedRoot_100_197.constraints_9 backend hashModel params i_0 i_1 w_5_0 w_40_0 w_41_0 w_59_0 w_91_0 w_94_0 w_111_0 w_112_0 w_113_0 w_114_0 w_116_0 w_117_0 w_118_0 w_119_0 w_38_0 w_39_0 w_80_0 w_80_1 w_80_2 w_80_3 w_105_1 w_106_0 w_107_0 w_108_0 w_109_0 w_110_0 w_110_1 w_110_2 w_110_3 w_115_0 w_115_1 w_115_2 w_115_3 w_120_0 w_120_1 w_120_2 w_120_3 ∧
    parallel_parallel_generatedRoot_100_197.constraints_10 backend hashModel params i_0 i_1 w_5_0 w_40_0 w_41_0 w_45_0 w_46_0 w_59_0 w_61_0 w_64_0 w_91_0 w_94_0 w_111_0 w_112_0 w_113_0 w_114_0 w_116_0 w_117_0 w_118_0 w_119_0 w_122_0 w_124_0 w_126_0 w_128_0 w_129_0 w_129_1 w_129_2 w_129_3 w_130_0 w_131_0 w_132_0 w_133_0 w_135_0 w_136_0 w_137_0 ∧
    parallel_parallel_generatedRoot_100_197.constraints_11 w_141_0 w_144_0 w_145_0 ∧
    parallel_parallel_generatedRoot_100_197.constraints_12 backend hashModel params i_0 i_1 w_5_0 w_146_0 w_149_0 w_150_0 w_151_0 w_151_1 w_152_0 w_153_0 w_154_0 w_155_0 w_156_0 w_157_0 w_158_0 w_158_1 w_159_0 w_160_0 ∧
    parallel_parallel_generatedRoot_100_197.constraints_13 w_161_0 w_164_0 w_158_1 w_162_0 w_163_0 w_165_0 w_166_0 ∧
    parallel_parallel_generatedRoot_100_197.constraints_14 backend hashModel params i_0 i_1 w_59_0 w_158_1 w_159_0 w_160_0 w_163_0 w_165_0 w_166_0 w_167_0 w_168_0 w_168_1 w_169_0 w_170_0 w_171_0 w_172_0 w_173_0 w_174_0 w_175_0 w_175_1 w_176_0 w_177_0 w_178_0 ∧
    parallel_parallel_generatedRoot_100_197.constraints_15 backend hashModel params i_0 i_1 w_5_0 w_59_0 w_146_0 w_147_0 w_161_0 w_164_0 w_145_0 w_175_1 w_176_0 w_177_0 w_178_0 w_179_0 w_180_0 w_180_1 w_180_2 w_180_3 w_181_0 w_181_1 w_182_0 w_183_0 w_184_0 w_185_0 w_186_0 w_187_0 w_188_0 w_188_1 w_189_0 w_190_0 ∧
    parallel_parallel_generatedRoot_100_197.constraints_16 w_191_0 w_194_0 w_188_1 w_192_0 w_193_0 w_195_0 w_196_0 ∧
    parallel_parallel_generatedRoot_100_197.constraints_17 backend hashModel params i_0 i_1 w_59_0 w_188_1 w_189_0 w_190_0 w_193_0 w_195_0 w_196_0 w_197_0 w_198_0 w_198_1 w_199_0 w_200_0 w_201_0 w_202_0 w_203_0 w_204_0 w_205_0 w_205_1 w_206_0 w_207_0 ∧
    parallel_parallel_generatedRoot_100_197.constraints_18 backend hashModel params i_0 i_1 w_5_0 w_59_0 w_141_0 w_142_0 w_191_0 w_194_0 w_211_0 w_212_0 w_213_0 w_214_0 w_140_0 w_180_0 w_180_1 w_180_2 w_180_3 w_205_1 w_206_0 w_207_0 w_208_0 w_209_0 w_210_0 w_210_1 w_210_2 w_210_3 w_215_0 w_215_1 w_215_2 w_215_3 ∧
    parallel_parallel_generatedRoot_100_197.constraints_19 backend hashModel params i_0 i_1 w_5_0 w_59_0 w_141_0 w_142_0 w_146_0 w_147_0 w_161_0 w_164_0 w_191_0 w_194_0 w_211_0 w_212_0 w_213_0 w_214_0 w_232_0 w_217_0 w_219_0 w_221_0 w_223_0 w_224_0 w_224_1 w_224_2 w_224_3 w_226_0 w_227_0 w_228_0 w_229_0 w_233_0 w_234_0 ∧
    parallel_parallel_generatedRoot_100_197.constraints_20 backend w_1_0 w_3_0 w_25_0 w_26_0 w_231_0 w_236_0 w_243_0 w_244_0 w_245_0 outputs

def parallel_parallel_generatedRoot_100_197 (backend : MxxRuntime.BackendContext) (hashModel : MxxRuntime.HashModel) (params : Params) (i_0 : Nat) (i_1 : Nat) (inputs : (parallel_parallel_generatedRoot_100_197.InputType)) (outputs : mxxMat7) : Prop :=
  ∃ witness : parallel_parallel_generatedRoot_100_197.Witness,
    parallel_parallel_generatedRoot_100_197.body backend hashModel params i_0 i_1 inputs outputs witness

abbrev parallel_generatedRoot_100.InputType : Type :=
  ByteArray × mxxMat3 × (Fin 8 → Int) × (Fin 2 → Int) × (Fin 32 → Int) × (Fin 32 → Int) × (Fin 35200 → Int) × (Fin 35200 → Int) × (Fin 176000 → Int) × (Fin 176000 → Int) × (Fin 1 → mxxMat0) × (Fin 1 → MxxRuntime.TrapdoorValue (mxxMat0) Unit) × ByteArray × (Fin 32 → Int) × (Fin 32 → Int) × ByteArray × (Fin 35200 → Int) × (Fin 35200 → Int) × (Fin 176000 → Int) × (Fin 176000 → Int) × ByteArray × ByteArray × ByteArray × (Fin 2 → mxxMat1) × (Fin 2 → mxxMat1) × (Fin 2 → mxxMat1) × (Fin 2 → mxxMat1) × ByteArray × (Fin 16 → mxxMat1) × (Fin 16 → mxxMat1) × (Fin 16 → mxxMat1) × (Fin 16 → mxxMat1) × ByteArray × Unit

abbrev parallel_generatedRoot_100.OutputType : Type :=
  (Fin 4 → mxxMat1) × (Fin 4 → mxxMat1) × (Fin 4 → mxxMat1) × (Fin 4 → mxxMat1) × (Fin 8 → mxxMat1) × (Fin 8 → mxxMat1) × (Fin 8 → mxxMat1) × (Fin 8 → mxxMat1) × (Fin 8 → mxxMat1) × (Fin 8 → mxxMat1) × (Fin 8 → mxxMat1) × (Fin 8 → mxxMat1) × (Fin 8 → mxxMat1) × (Fin 8 → mxxMat1) × (Fin 8 → mxxMat1) × (Fin 8 → mxxMat1) × (Fin 8 → mxxMat1) × (Fin 8 → mxxMat1) × (Fin 8 → mxxMat1) × (Fin 8 → mxxMat1) × (Fin 7 → mxxMat1) × (Fin 7 → mxxMat1) × (Fin 7 → mxxMat1) × (Fin 7 → mxxMat1) × (Fin 8 → mxxMat1) × (Fin 8 → mxxMat1) × (Fin 8 → mxxMat1) × (Fin 8 → mxxMat1) × (Fin 1 → mxxMat1) × (Fin 1 → mxxMat1) × (Fin 16 → mxxMat1) × (Fin 16 → mxxMat1) × (Fin 16 → mxxMat1) × (Fin 16 → mxxMat1) × (Fin 17600 → mxxMat1) × (Fin 17600 → mxxMat1) × (Fin 17600 → mxxMat1) × (Fin 17600 → mxxMat1) × (Fin 88000 → mxxMat1) × (Fin 88000 → mxxMat1) × (Fin 88000 → mxxMat1) × (Fin 88000 → mxxMat1) × (Fin 250 → mxxMat7) × (Fin 250 → mxxMat7) × (Fin 250 → mxxMat7) × (Fin 250 → mxxMat7) × (Fin 2000 → mxxMat7) × (Fin 2000 → mxxMat7) × (Fin 270 → mxxMat7) × Unit

set_option genInjectivity false in
set_option genSizeOf false in
structure parallel_generatedRoot_100.Witness where
  w_6_0 : Fin 4 → Int
  w_7_0 : Fin 4 → mxxMat1
  w_7_1 : Fin 4 → mxxMat1
  w_7_2 : Fin 4 → mxxMat1
  w_7_3 : Fin 4 → mxxMat1
  w_8_0 : Fin 8 → mxxMat1
  w_8_1 : Fin 8 → mxxMat1
  w_8_2 : Fin 8 → mxxMat1
  w_8_3 : Fin 8 → mxxMat1
  w_9_0 : Fin 8 → mxxMat1
  w_9_1 : Fin 8 → mxxMat1
  w_9_2 : Fin 8 → mxxMat1
  w_9_3 : Fin 8 → mxxMat1
  w_10_0 : Fin 8 → mxxMat1
  w_10_1 : Fin 8 → mxxMat1
  w_10_2 : Fin 8 → mxxMat1
  w_10_3 : Fin 8 → mxxMat1
  w_11_0 : Fin 8 → mxxMat1
  w_11_1 : Fin 8 → mxxMat1
  w_11_2 : Fin 8 → mxxMat1
  w_11_3 : Fin 8 → mxxMat1
  w_12_0 : Fin 7 → mxxMat1
  w_12_1 : Fin 7 → mxxMat1
  w_12_2 : Fin 7 → mxxMat1
  w_12_3 : Fin 7 → mxxMat1
  w_13_0 : Fin 8 → mxxMat1
  w_13_1 : Fin 8 → mxxMat1
  w_13_2 : Fin 8 → mxxMat1
  w_13_3 : Fin 8 → mxxMat1
  w_17_0 : Fin 1 → mxxMat3
  w_18_0 : Fin 1 → mxxMat1
  w_18_1 : Fin 1 → mxxMat1
  w_18_2 : Fin 1 → mxxMat1
  w_18_3 : Fin 1 → mxxMat1
  w_24_0 : Fin 16 → mxxMat1
  w_24_1 : Fin 16 → mxxMat1
  w_24_2 : Fin 16 → mxxMat1
  w_24_3 : Fin 16 → mxxMat1
  w_28_0 : Fin 16 → mxxMat1
  w_28_1 : Fin 16 → mxxMat1
  w_28_2 : Fin 16 → mxxMat1
  w_28_3 : Fin 16 → mxxMat1
  w_32_0 : Fin 17600 → mxxMat1
  w_32_1 : Fin 17600 → mxxMat1
  w_32_2 : Fin 17600 → mxxMat1
  w_32_3 : Fin 17600 → mxxMat1
  w_36_0 : Fin 17600 → mxxMat1
  w_36_1 : Fin 17600 → mxxMat1
  w_36_2 : Fin 17600 → mxxMat1
  w_36_3 : Fin 17600 → mxxMat1
  w_40_0 : Fin 88000 → mxxMat1
  w_40_1 : Fin 88000 → mxxMat1
  w_40_2 : Fin 88000 → mxxMat1
  w_40_3 : Fin 88000 → mxxMat1
  w_44_0 : Fin 88000 → mxxMat1
  w_44_1 : Fin 88000 → mxxMat1
  w_44_2 : Fin 88000 → mxxMat1
  w_44_3 : Fin 88000 → mxxMat1
  w_55_0 : Int
  w_61_0 : Int
  w_62_0 : Fin 50 → mxxMat2
  w_62_1 : Fin 50 → mxxMat2
  w_63_0 : mxxMat2
  w_64_0 : mxxMat2
  w_66_0 : mxxMat2
  w_67_0 : mxxMat2
  w_69_0 : mxxMat2
  w_69_1 : mxxMat2
  w_70_0 : mxxMat1
  w_71_0 : mxxMat1
  w_72_0 : mxxMat1
  w_73_0 : mxxMat1
  w_74_0 : mxxMat1
  w_75_0 : mxxMat1
  w_76_0 : Fin 50 → mxxMat2
  w_76_1 : Fin 50 → mxxMat2
  w_77_0 : mxxMat2
  w_78_0 : mxxMat2
  w_80_0 : mxxMat2
  w_81_0 : mxxMat2
  w_83_0 : mxxMat2
  w_83_1 : mxxMat2
  w_84_0 : mxxMat1
  w_85_0 : mxxMat1
  w_86_0 : mxxMat1
  w_87_0 : mxxMat1
  w_88_0 : mxxMat1
  w_88_1 : mxxMat1
  w_88_2 : mxxMat1
  w_88_3 : mxxMat1
  w_89_0 : Fin 50 → mxxMat2
  w_89_1 : Fin 50 → mxxMat2
  w_90_0 : mxxMat2
  w_91_0 : mxxMat2
  w_93_0 : mxxMat2
  w_94_0 : mxxMat2
  w_96_0 : mxxMat2
  w_96_1 : mxxMat2
  w_97_0 : mxxMat1
  w_98_0 : mxxMat1
  w_99_0 : mxxMat1
  w_100_0 : mxxMat1
  w_101_0 : mxxMat1
  w_102_0 : mxxMat1
  w_103_0 : Fin 50 → mxxMat2
  w_103_1 : Fin 50 → mxxMat2
  w_104_0 : mxxMat2
  w_105_0 : mxxMat2
  w_107_0 : mxxMat2
  w_108_0 : mxxMat2
  w_110_0 : mxxMat2
  w_110_1 : mxxMat2
  w_111_0 : mxxMat1
  w_112_0 : mxxMat1
  w_113_0 : mxxMat1
  w_114_0 : mxxMat1
  w_115_0 : mxxMat1
  w_115_1 : mxxMat1
  w_115_2 : mxxMat1
  w_115_3 : mxxMat1
  w_116_0 : mxxMat1
  w_116_1 : mxxMat1
  w_116_2 : mxxMat1
  w_116_3 : mxxMat1
  w_117_0 : mxxMat1
  w_117_1 : mxxMat1
  w_117_2 : mxxMat1
  w_117_3 : mxxMat1
  w_118_0 : mxxMat1
  w_118_1 : mxxMat1
  w_118_2 : mxxMat1
  w_118_3 : mxxMat1
  w_132_0 : Fin 250 → mxxMat7
  w_134_0 : Fin 250 → mxxMat7
  w_137_0 : mxxMat1
  w_143_0 : Int
  w_143_1 : Int
  w_148_0 : mxxMat1
  w_150_0 : mxxMat1
  w_152_0 : mxxMat1
  w_154_0 : Fin 50 → mxxMat2
  w_154_1 : Fin 50 → mxxMat2
  w_155_0 : mxxMat2
  w_156_0 : mxxMat2
  w_158_0 : mxxMat2
  w_159_0 : mxxMat2
  w_161_0 : mxxMat2
  w_161_1 : mxxMat2
  w_162_0 : mxxMat1
  w_163_0 : mxxMat1
  w_164_0 : mxxMat1
  w_165_0 : mxxMat1
  w_166_0 : mxxMat1
  w_167_0 : mxxMat1
  w_168_0 : Fin 50 → mxxMat2
  w_168_1 : Fin 50 → mxxMat2
  w_169_0 : mxxMat2
  w_170_0 : mxxMat2
  w_172_0 : mxxMat2
  w_173_0 : mxxMat2
  w_175_0 : mxxMat2
  w_175_1 : mxxMat2
  w_176_0 : mxxMat1
  w_177_0 : mxxMat1
  w_178_0 : mxxMat1
  w_179_0 : mxxMat1
  w_180_0 : mxxMat1
  w_180_1 : mxxMat1
  w_180_2 : mxxMat1
  w_180_3 : mxxMat1
  w_181_0 : Fin 250 → mxxMat7
  w_187_0 : Fin 250 → mxxMat7
  w_193_0 : Fin 2000 → mxxMat7
  w_195_0 : Fin 2000 → mxxMat7
  w_196_0 : mxxMat0
  w_197_0 : Fin 270 → mxxMat7

abbrev parallel_generatedRoot_100.constraints_9 (backend : MxxRuntime.BackendContext) (hashModel : MxxRuntime.HashModel) (params : Params) (i_0 : Nat) (w_0_0 : ByteArray) (w_45_0 : Fin 1 → mxxMat0) (w_46_0 : Fin 1 → MxxRuntime.TrapdoorValue (mxxMat0) Unit) (w_48_0 : ByteArray) (w_120_0 : Fin 35200 → Int) (w_123_0 : Fin 35200 → Int) (w_126_0 : Fin 176000 → Int) (w_129_0 : Fin 176000 → Int) (w_135_0 : ByteArray) (w_182_0 : ByteArray) (w_183_0 : Fin 2 → mxxMat1) (w_184_0 : Fin 2 → mxxMat1) (w_185_0 : Fin 2 → mxxMat1) (w_186_0 : Fin 2 → mxxMat1) (w_188_0 : ByteArray) (w_189_0 : Fin 16 → mxxMat1) (w_190_0 : Fin 16 → mxxMat1) (w_191_0 : Fin 16 → mxxMat1) (w_192_0 : Fin 16 → mxxMat1) (w_194_0 : ByteArray) (w_5_0 : Int) (w_7_0 : Fin 4 → mxxMat1) (w_7_1 : Fin 4 → mxxMat1) (w_7_2 : Fin 4 → mxxMat1) (w_7_3 : Fin 4 → mxxMat1) (w_8_0 : Fin 8 → mxxMat1) (w_8_1 : Fin 8 → mxxMat1) (w_8_2 : Fin 8 → mxxMat1) (w_8_3 : Fin 8 → mxxMat1) (w_9_0 : Fin 8 → mxxMat1) (w_9_1 : Fin 8 → mxxMat1) (w_9_2 : Fin 8 → mxxMat1) (w_9_3 : Fin 8 → mxxMat1) (w_10_0 : Fin 8 → mxxMat1) (w_10_1 : Fin 8 → mxxMat1) (w_10_2 : Fin 8 → mxxMat1) (w_10_3 : Fin 8 → mxxMat1) (w_11_0 : Fin 8 → mxxMat1) (w_11_1 : Fin 8 → mxxMat1) (w_11_2 : Fin 8 → mxxMat1) (w_11_3 : Fin 8 → mxxMat1) (w_12_0 : Fin 7 → mxxMat1) (w_12_1 : Fin 7 → mxxMat1) (w_12_2 : Fin 7 → mxxMat1) (w_12_3 : Fin 7 → mxxMat1) (w_13_0 : Fin 8 → mxxMat1) (w_13_1 : Fin 8 → mxxMat1) (w_13_2 : Fin 8 → mxxMat1) (w_13_3 : Fin 8 → mxxMat1) (w_18_2 : Fin 1 → mxxMat1) (w_18_3 : Fin 1 → mxxMat1) (w_21_0 : Int) (w_24_2 : Fin 16 → mxxMat1) (w_24_3 : Fin 16 → mxxMat1) (w_28_2 : Fin 16 → mxxMat1) (w_28_3 : Fin 16 → mxxMat1) (w_32_2 : Fin 17600 → mxxMat1) (w_32_3 : Fin 17600 → mxxMat1) (w_36_2 : Fin 17600 → mxxMat1) (w_36_3 : Fin 17600 → mxxMat1) (w_40_2 : Fin 88000 → mxxMat1) (w_40_3 : Fin 88000 → mxxMat1) (w_44_2 : Fin 88000 → mxxMat1) (w_44_3 : Fin 88000 → mxxMat1) (w_118_0 : mxxMat1) (w_118_1 : mxxMat1) (w_118_2 : mxxMat1) (w_118_3 : mxxMat1) (w_122_0 : Int) (w_125_0 : Int) (w_128_0 : Int) (w_131_0 : Int) (w_132_0 : Fin 250 → mxxMat7) (w_134_0 : Fin 250 → mxxMat7) (w_136_0 : mxxMat1) (w_176_0 : mxxMat1) (w_177_0 : mxxMat1) (w_178_0 : mxxMat1) (w_179_0 : mxxMat1) (w_180_0 : mxxMat1) (w_180_1 : mxxMat1) (w_180_2 : mxxMat1) (w_180_3 : mxxMat1) (w_181_0 : Fin 250 → mxxMat7) (w_187_0 : Fin 250 → mxxMat7) (w_193_0 : Fin 2000 → mxxMat7) (w_195_0 : Fin 2000 → mxxMat7) (w_196_0 : mxxMat0) (w_197_0 : Fin 270 → mxxMat7) (outputs : (parallel_generatedRoot_100.OutputType)) : Prop :=
  MxxIR.IterRuns (fun (i : Nat) (current next : mxxMat1 × mxxMat1 × mxxMat1 × mxxMat1 × Unit) => scope_963 backend hashModel params i_0 i (current.1, (current.2.1, (current.2.2.1, (current.2.2.2.1, (w_48_0, (w_176_0, (w_7_0, (w_7_1, (w_177_0, (w_7_2, (w_7_3, (w_178_0, (w_179_0, ()))))))))))))) next) (Int.toNat (4)) (w_136_0, (w_136_0, (w_136_0, (w_136_0, ())))) (w_180_0, (w_180_1, (w_180_2, (w_180_3, ())))) ∧
  (250) = 250 ∧
  (∀ i : Fin 250, parallel_parallel_generatedRoot_100_181 backend hashModel params i_0 i (w_45_0, (w_46_0, (w_118_1, (w_48_0, (w_135_0, (w_180_0, (w_180_1, (w_120_0, (w_122_0, (w_123_0, (w_125_0, (w_0_0, (w_32_2, (w_32_3, (w_36_2, (w_36_3, (w_9_0, (w_9_1, (w_9_2, (w_9_3, (w_13_0, (w_13_1, (w_13_2, (w_13_3, (w_126_0, (w_128_0, (w_129_0, (w_131_0, (w_40_2, (w_40_3, (w_44_2, (w_44_3, (w_10_0, (w_10_1, (w_10_2, (w_10_3, (w_118_3, (w_180_2, (w_180_3, ()))))))))))))))))))))))))))))))))))))))) (w_181_0 i)) ∧
  (250) = 250 ∧
  (∀ i : Fin 250, parallel_parallel_generatedRoot_100_187 backend hashModel params i_0 i (w_45_0, (w_46_0, (w_118_1, (w_48_0, (w_182_0, (w_183_0, (w_5_0, (w_21_0, (w_184_0, (w_118_3, (w_120_0, (w_122_0, (w_123_0, (w_125_0, (w_0_0, (w_32_2, (w_32_3, (w_36_2, (w_36_3, (w_9_0, (w_9_1, (w_9_2, (w_9_3, (w_13_0, (w_13_1, (w_13_2, (w_13_3, (w_126_0, (w_128_0, (w_129_0, (w_131_0, (w_40_2, (w_40_3, (w_44_2, (w_44_3, (w_10_0, (w_10_1, (w_10_2, (w_10_3, (w_185_0, (w_186_0, ()))))))))))))))))))))))))))))))))))))))))) (w_187_0 i)) ∧
  (2000) = 2000 ∧
  (∀ i : Fin 2000, parallel_parallel_generatedRoot_100_193 backend hashModel params i_0 i (w_45_0, (w_46_0, (w_118_1, (w_48_0, (w_188_0, (w_189_0, (w_5_0, (w_21_0, (w_190_0, (w_118_3, (w_120_0, (w_122_0, (w_123_0, (w_125_0, (w_0_0, (w_32_2, (w_32_3, (w_36_2, (w_36_3, (w_9_0, (w_9_1, (w_9_2, (w_9_3, (w_13_0, (w_13_1, (w_13_2, (w_13_3, (w_126_0, (w_128_0, (w_129_0, (w_131_0, (w_40_2, (w_40_3, (w_44_2, (w_44_3, (w_10_0, (w_10_1, (w_10_2, (w_10_3, (w_191_0, (w_192_0, ()))))))))))))))))))))))))))))))))))))))))) (w_193_0 i)) ∧
  (2000) = 2000 ∧
  (∀ i : Fin 2000, parallel_parallel_generatedRoot_100_195 backend hashModel params i_0 i (w_45_0, (w_46_0, (w_118_1, (w_48_0, (w_194_0, (w_118_0, (w_12_0, (w_12_1, (w_12_2, (w_12_3, (w_118_2, (w_118_3, (w_120_0, (w_122_0, (w_123_0, (w_125_0, (w_0_0, (w_32_2, (w_32_3, (w_36_2, (w_36_3, (w_9_0, (w_9_1, (w_9_2, (w_9_3, (w_13_0, (w_13_1, (w_13_2, (w_13_3, (w_126_0, (w_128_0, (w_129_0, (w_131_0, (w_40_2, (w_40_3, (w_44_2, (w_44_3, (w_10_0, (w_10_1, (w_10_2, (w_10_3, ()))))))))))))))))))))))))))))))))))))))))) (w_195_0 i)) ∧
  MxxRuntime.familyGetStatic w_45_0 (0) w_196_0 ∧
  (270) = 270 ∧
  (∀ i : Fin 270, parallel_parallel_generatedRoot_100_197 backend hashModel params i_0 i (w_45_0, (w_46_0, (w_118_1, (w_48_0, (w_196_0, (w_120_0, (w_122_0, (w_123_0, (w_125_0, (w_0_0, (w_32_2, (w_32_3, (w_36_2, (w_36_3, (w_9_0, (w_9_1, (w_9_2, (w_9_3, (w_13_0, (w_13_1, (w_13_2, (w_13_3, (w_126_0, (w_128_0, (w_129_0, (w_131_0, (w_40_2, (w_40_3, (w_44_2, (w_44_3, (w_10_0, (w_10_1, (w_10_2, (w_10_3, (w_118_3, ()))))))))))))))))))))))))))))))))))) (w_197_0 i)) ∧
  outputs = (w_7_0, (w_7_1, (w_7_2, (w_7_3, (w_8_0, (w_8_1, (w_8_2, (w_8_3, (w_9_0, (w_9_1, (w_9_2, (w_9_3, (w_10_0, (w_10_1, (w_10_2, (w_10_3, (w_11_0, (w_11_1, (w_11_2, (w_11_3, (w_12_0, (w_12_1, (w_12_2, (w_12_3, (w_13_0, (w_13_1, (w_13_2, (w_13_3, (w_18_2, (w_18_3, (w_24_2, (w_24_3, (w_28_2, (w_28_3, (w_32_2, (w_32_3, (w_36_2, (w_36_3, (w_40_2, (w_40_3, (w_44_2, (w_44_3, (w_132_0, (w_134_0, (w_181_0, (w_187_0, (w_193_0, (w_195_0, (w_197_0, ())))))))))))))))))))))))))))))))))))))))))))))))))

abbrev parallel_generatedRoot_100.constraints_8 (backend : MxxRuntime.BackendContext) (hashModel : MxxRuntime.HashModel) (params : Params) (i_0 : Nat) (w_168_0 : Fin 50 → mxxMat2) (w_168_1 : Fin 50 → mxxMat2) (w_171_0 : mxxMat2) (w_173_0 : mxxMat2) (w_174_0 : mxxMat2) (w_175_0 : mxxMat2) (w_175_1 : mxxMat2) (w_176_0 : mxxMat1) (w_177_0 : mxxMat1) (w_178_0 : mxxMat1) (w_179_0 : mxxMat1) : Prop :=
  MxxRuntime.familyGetStatic w_168_1 (1) w_173_0 ∧
  0 ≤ (48) ∧
  MxxIR.IterRuns (fun (i : Nat) (current next : mxxMat2 × mxxMat2 × Unit) => scope_962 backend hashModel params i_0 i (current.1, (current.2.1, (w_168_0, (w_168_1, ())))) next) (Int.toNat (48)) (w_171_0, (w_174_0, ())) (w_175_0, (w_175_1, ())) ∧
  0 ≤ 0 ∧
  0 < 1 ∧
  1 ≤ 1 ∧
  0 ≤ 0 ∧
  0 < 25 ∧
  25 ≤ 50 ∧
  MxxRuntime.sliceMatrix w_175_0 0 1 0 25 w_176_0 ∧
  0 ≤ 0 ∧
  0 < 1 ∧
  1 ≤ 1 ∧
  0 ≤ 25 ∧
  25 < 50 ∧
  50 ≤ 50 ∧
  MxxRuntime.sliceMatrix w_175_0 0 1 25 50 w_177_0 ∧
  0 ≤ 0 ∧
  0 < 1 ∧
  1 ≤ 1 ∧
  0 ≤ 0 ∧
  0 < 25 ∧
  25 ≤ 50 ∧
  MxxRuntime.sliceMatrix w_175_1 0 1 0 25 w_178_0 ∧
  0 ≤ 0 ∧
  0 < 1 ∧
  1 ≤ 1 ∧
  0 ≤ 25 ∧
  25 < 50 ∧
  50 ≤ 50 ∧
  MxxRuntime.sliceMatrix w_175_1 0 1 25 50 w_179_0 ∧
  0 ≤ (4)

abbrev parallel_generatedRoot_100.constraints_7 (backend : MxxRuntime.BackendContext) (hashModel : MxxRuntime.HashModel) (params : Params) (i_0 : Nat) (w_0_0 : ByteArray) (w_18_2 : Fin 1 → mxxMat1) (w_18_3 : Fin 1 → mxxMat1) (w_161_0 : mxxMat2) (w_161_1 : mxxMat2) (w_162_0 : mxxMat1) (w_163_0 : mxxMat1) (w_164_0 : mxxMat1) (w_165_0 : mxxMat1) (w_166_0 : mxxMat1) (w_167_0 : mxxMat1) (w_168_0 : Fin 50 → mxxMat2) (w_168_1 : Fin 50 → mxxMat2) (w_169_0 : mxxMat2) (w_170_0 : mxxMat2) (w_172_0 : mxxMat2) : Prop :=
  0 ≤ 0 ∧
  0 < 25 ∧
  25 ≤ 50 ∧
  MxxRuntime.sliceMatrix w_161_0 0 1 0 25 w_162_0 ∧
  0 ≤ 0 ∧
  0 < 1 ∧
  1 ≤ 1 ∧
  0 ≤ 25 ∧
  25 < 50 ∧
  50 ≤ 50 ∧
  MxxRuntime.sliceMatrix w_161_0 0 1 25 50 w_163_0 ∧
  MxxRuntime.familyGetStatic w_18_2 (0) w_164_0 ∧
  MxxRuntime.familyGetStatic w_18_3 (0) w_165_0 ∧
  0 ≤ 0 ∧
  0 < 1 ∧
  1 ≤ 1 ∧
  0 ≤ 0 ∧
  0 < 25 ∧
  25 ≤ 50 ∧
  MxxRuntime.sliceMatrix w_161_1 0 1 0 25 w_166_0 ∧
  0 ≤ 0 ∧
  0 < 1 ∧
  1 ≤ 1 ∧
  0 ≤ 25 ∧
  25 < 50 ∧
  50 ≤ 50 ∧
  MxxRuntime.sliceMatrix w_161_1 0 1 25 50 w_167_0 ∧
  (50) = 50 ∧
  (∀ i : Fin 50, parallel_parallel_generatedRoot_100_168 backend hashModel params i_0 i (w_162_0, (w_0_0, (w_163_0, (w_164_0, (w_165_0, (w_166_0, (w_167_0, ()))))))) ((w_168_0 i), ((w_168_1 i), ()))) ∧
  MxxRuntime.familyGetStatic w_168_0 (0) w_169_0 ∧
  MxxRuntime.familyGetStatic w_168_0 (1) w_170_0 ∧
  MxxRuntime.familyGetStatic w_168_1 (0) w_172_0

abbrev parallel_generatedRoot_100.constraints_6 (backend : MxxRuntime.BackendContext) (hashModel : MxxRuntime.HashModel) (params : Params) (i_0 : Nat) (w_0_0 : ByteArray) (w_45_0 : Fin 1 → mxxMat0) (w_46_0 : Fin 1 → MxxRuntime.TrapdoorValue (mxxMat0) Unit) (w_48_0 : ByteArray) (w_50_0 : Fin 32 → Int) (w_56_0 : Fin 32 → Int) (w_119_0 : ByteArray) (w_120_0 : Fin 35200 → Int) (w_123_0 : Fin 35200 → Int) (w_126_0 : Fin 176000 → Int) (w_129_0 : Fin 176000 → Int) (w_133_0 : ByteArray) (w_8_0 : Fin 8 → mxxMat1) (w_8_1 : Fin 8 → mxxMat1) (w_8_2 : Fin 8 → mxxMat1) (w_8_3 : Fin 8 → mxxMat1) (w_9_0 : Fin 8 → mxxMat1) (w_9_1 : Fin 8 → mxxMat1) (w_9_2 : Fin 8 → mxxMat1) (w_9_3 : Fin 8 → mxxMat1) (w_10_0 : Fin 8 → mxxMat1) (w_10_1 : Fin 8 → mxxMat1) (w_10_2 : Fin 8 → mxxMat1) (w_10_3 : Fin 8 → mxxMat1) (w_11_0 : Fin 8 → mxxMat1) (w_11_1 : Fin 8 → mxxMat1) (w_11_2 : Fin 8 → mxxMat1) (w_11_3 : Fin 8 → mxxMat1) (w_13_0 : Fin 8 → mxxMat1) (w_13_1 : Fin 8 → mxxMat1) (w_13_2 : Fin 8 → mxxMat1) (w_13_3 : Fin 8 → mxxMat1) (w_24_2 : Fin 16 → mxxMat1) (w_24_3 : Fin 16 → mxxMat1) (w_28_2 : Fin 16 → mxxMat1) (w_28_3 : Fin 16 → mxxMat1) (w_32_2 : Fin 17600 → mxxMat1) (w_32_3 : Fin 17600 → mxxMat1) (w_36_2 : Fin 17600 → mxxMat1) (w_36_3 : Fin 17600 → mxxMat1) (w_40_2 : Fin 88000 → mxxMat1) (w_40_3 : Fin 88000 → mxxMat1) (w_44_2 : Fin 88000 → mxxMat1) (w_44_3 : Fin 88000 → mxxMat1) (w_47_0 : mxxMat1) (w_49_0 : mxxMat1) (w_52_0 : Int) (w_58_0 : Int) (w_115_0 : mxxMat1) (w_115_1 : mxxMat1) (w_115_2 : mxxMat1) (w_115_3 : mxxMat1) (w_116_0 : mxxMat1) (w_116_1 : mxxMat1) (w_116_2 : mxxMat1) (w_116_3 : mxxMat1) (w_117_0 : mxxMat1) (w_117_1 : mxxMat1) (w_117_2 : mxxMat1) (w_117_3 : mxxMat1) (w_118_0 : mxxMat1) (w_118_1 : mxxMat1) (w_118_2 : mxxMat1) (w_118_3 : mxxMat1) (w_122_0 : Int) (w_125_0 : Int) (w_128_0 : Int) (w_131_0 : Int) (w_132_0 : Fin 250 → mxxMat7) (w_134_0 : Fin 250 → mxxMat7) (w_137_0 : mxxMat1) (w_140_0 : Int) (w_141_0 : Int) (w_142_0 : Int) (w_143_0 : Int) (w_143_1 : Int) (w_147_0 : mxxMat1) (w_148_0 : mxxMat1) (w_149_0 : mxxMat1) (w_150_0 : mxxMat1) (w_151_0 : mxxMat1) (w_152_0 : mxxMat1) (w_153_0 : mxxMat1) (w_154_0 : Fin 50 → mxxMat2) (w_154_1 : Fin 50 → mxxMat2) (w_155_0 : mxxMat2) (w_156_0 : mxxMat2) (w_157_0 : mxxMat2) (w_158_0 : mxxMat2) (w_159_0 : mxxMat2) (w_160_0 : mxxMat2) (w_161_0 : mxxMat2) (w_161_1 : mxxMat2) : Prop :=
  0 ≤ (8) ∧
  MxxIR.IterRuns (fun (i : Nat) (current next : mxxMat1 × mxxMat1 × mxxMat1 × mxxMat1 × Unit) => scope_957 backend hashModel params i_0 i (current.1, (current.2.1, (current.2.2.1, (current.2.2.2.1, (w_48_0, (w_115_0, (w_8_0, (w_8_1, (w_115_1, (w_8_2, (w_8_3, (w_115_2, (w_115_3, ()))))))))))))) next) (Int.toNat (8)) (w_49_0, (w_49_0, (w_49_0, (w_49_0, ())))) (w_116_0, (w_116_1, (w_116_2, (w_116_3, ())))) ∧
  0 ≤ (8) ∧
  MxxIR.IterRuns (fun (i : Nat) (current next : mxxMat1 × mxxMat1 × mxxMat1 × mxxMat1 × Unit) => scope_958 backend hashModel params i_0 i (current.1, (current.2.1, (current.2.2.1, (current.2.2.2.1, (w_48_0, (w_116_0, (w_11_0, (w_11_1, (w_116_1, (w_11_2, (w_11_3, (w_116_2, (w_116_3, ()))))))))))))) next) (Int.toNat (8)) (w_47_0, (w_47_0, (w_47_0, (w_47_0, ())))) (w_117_0, (w_117_1, (w_117_2, (w_117_3, ())))) ∧
  0 ≤ (7) ∧
  MxxIR.IterRuns (fun (i : Nat) (current next : mxxMat1 × mxxMat1 × mxxMat1 × mxxMat1 × Unit) => scope_959 backend hashModel params i_0 i (current.1, (current.2.1, (current.2.2.1, (current.2.2.2.1, (w_48_0, (w_50_0, (w_52_0, (w_56_0, (w_58_0, (w_0_0, (w_24_2, (w_24_3, (w_28_2, (w_28_3, (w_8_0, (w_8_1, (w_8_2, (w_8_3, (w_11_0, (w_11_1, (w_11_2, (w_11_3, ())))))))))))))))))))))) next) (Int.toNat (7)) (w_117_0, (w_117_1, (w_117_2, (w_117_3, ())))) (w_118_0, (w_118_1, (w_118_2, (w_118_3, ())))) ∧
  (250) = 250 ∧
  (∀ i : Fin 250, parallel_parallel_generatedRoot_100_132 backend hashModel params i_0 i (w_45_0, (w_46_0, (w_118_1, (w_48_0, (w_119_0, (w_120_0, (w_122_0, (w_123_0, (w_125_0, (w_0_0, (w_32_2, (w_32_3, (w_36_2, (w_36_3, (w_9_0, (w_9_1, (w_9_2, (w_9_3, (w_13_0, (w_13_1, (w_13_2, (w_13_3, (w_126_0, (w_128_0, (w_129_0, (w_131_0, (w_40_2, (w_40_3, (w_44_2, (w_44_3, (w_10_0, (w_10_1, (w_10_2, (w_10_3, (w_118_3, ()))))))))))))))))))))))))))))))))))) (w_132_0 i)) ∧
  (250) = 250 ∧
  (∀ i : Fin 250, parallel_parallel_generatedRoot_100_134 backend hashModel params i_0 i (w_45_0, (w_46_0, (w_118_1, (w_48_0, (w_133_0, (w_120_0, (w_122_0, (w_123_0, (w_125_0, (w_0_0, (w_32_2, (w_32_3, (w_36_2, (w_36_3, (w_9_0, (w_9_1, (w_9_2, (w_9_3, (w_13_0, (w_13_1, (w_13_2, (w_13_3, (w_126_0, (w_128_0, (w_129_0, (w_131_0, (w_40_2, (w_40_3, (w_44_2, (w_44_3, (w_10_0, (w_10_1, (w_10_2, (w_10_3, (w_118_3, ()))))))))))))))))))))))))))))))))))) (w_134_0 i)) ∧
  (2) ≠ 0 ∧
  MxxRuntime.hashSample (hashModel) ([114, 110, 115, 45, 98, 103, 103, 47, 114, 111, 111, 116, 45, 105, 110, 112, 117, 116, 47, 100, 105, 111, 50, 47, 108, 97, 98, 101, 108, 45, 48]) ([.bytes [109, 101, 109, 98, 101, 114], .integer (1), .bytes [100, 111, 109, 97, 105, 110], .u64Le ((Int.fdiv ((Int.ofNat i_0)) (2))), .bytes [99, 111, 109, 112, 111, 110, 101, 110, 116], .u64Le (0)]) (w_48_0) w_137_0 ∧
  0 ≤ (0) ∧
  0 ≤ (1) ∧
  MxxIR.IterRuns (fun (i : Nat) (current next : Int × Int × Unit) => scope_960 backend hashModel params i_0 i (current.1, (current.2.1, (w_142_0, ()))) next) (Int.toNat (1)) (w_140_0, (w_141_0, ())) (w_143_0, (w_143_1, ())) ∧
  (2) ≠ 0 ∧
  MxxRuntime.hashSample (hashModel) ([114, 110, 115, 45, 98, 103, 103, 47, 114, 111, 111, 116, 45, 105, 110, 112, 117, 116, 47, 100, 105, 111, 50, 47, 108, 97, 98, 101, 108, 45, 48]) ([.bytes [109, 101, 109, 98, 101, 114], .integer (1), .bytes [100, 111, 109, 97, 105, 110], .u64Le ((Int.fdiv ((Int.ofNat i_0)) (2))), .bytes [99, 111, 109, 112, 111, 110, 101, 110, 116], .u64Le (1)]) (w_48_0) w_148_0 ∧
  (2) ≠ 0 ∧
  MxxRuntime.hashSample (hashModel) ([114, 110, 115, 45, 98, 103, 103, 47, 114, 111, 111, 116, 45, 105, 110, 112, 117, 116, 47, 100, 105, 111, 50, 47, 108, 97, 98, 101, 108, 45, 48]) ([.bytes [109, 101, 109, 98, 101, 114], .integer (1), .bytes [100, 111, 109, 97, 105, 110], .u64Le ((Int.fdiv ((Int.ofNat i_0)) (2))), .bytes [99, 111, 109, 112, 111, 110, 101, 110, 116], .u64Le (2)]) (w_48_0) w_150_0 ∧
  (2) ≠ 0 ∧
  MxxRuntime.hashSample (hashModel) ([114, 110, 115, 45, 98, 103, 103, 47, 114, 111, 111, 116, 45, 105, 110, 112, 117, 116, 47, 100, 105, 111, 50, 47, 108, 97, 98, 101, 108, 45, 48]) ([.bytes [109, 101, 109, 98, 101, 114], .integer (1), .bytes [100, 111, 109, 97, 105, 110], .u64Le ((Int.fdiv ((Int.ofNat i_0)) (2))), .bytes [99, 111, 109, 112, 111, 110, 101, 110, 116], .u64Le (3)]) (w_48_0) w_152_0 ∧
  (50) = 50 ∧
  (∀ i : Fin 50, parallel_parallel_generatedRoot_100_154 backend hashModel params i_0 i (w_147_0, (w_48_0, (w_149_0, (w_151_0, (w_153_0, ()))))) ((w_154_0 i), ((w_154_1 i), ()))) ∧
  MxxRuntime.familyGetStatic w_154_0 (0) w_155_0 ∧
  MxxRuntime.familyGetStatic w_154_0 (1) w_156_0 ∧
  MxxRuntime.familyGetStatic w_154_1 (0) w_158_0 ∧
  MxxRuntime.familyGetStatic w_154_1 (1) w_159_0 ∧
  0 ≤ (48) ∧
  MxxIR.IterRuns (fun (i : Nat) (current next : mxxMat2 × mxxMat2 × Unit) => scope_961 backend hashModel params i_0 i (current.1, (current.2.1, (w_154_0, (w_154_1, ())))) next) (Int.toNat (48)) (w_157_0, (w_160_0, ())) (w_161_0, (w_161_1, ())) ∧
  0 ≤ 0 ∧
  0 < 1 ∧
  1 ≤ 1

abbrev parallel_generatedRoot_100.constraints_5 (backend : MxxRuntime.BackendContext) (hashModel : MxxRuntime.HashModel) (params : Params) (i_0 : Nat) (w_0_0 : ByteArray) (w_48_0 : ByteArray) (w_50_0 : Fin 32 → Int) (w_28_2 : Fin 16 → mxxMat1) (w_28_3 : Fin 16 → mxxMat1) (w_52_0 : Int) (w_88_0 : mxxMat1) (w_88_1 : mxxMat1) (w_88_2 : mxxMat1) (w_88_3 : mxxMat1) (w_103_0 : Fin 50 → mxxMat2) (w_103_1 : Fin 50 → mxxMat2) (w_106_0 : mxxMat2) (w_109_0 : mxxMat2) (w_110_0 : mxxMat2) (w_110_1 : mxxMat2) (w_111_0 : mxxMat1) (w_112_0 : mxxMat1) (w_113_0 : mxxMat1) (w_114_0 : mxxMat1) (w_115_0 : mxxMat1) (w_115_1 : mxxMat1) (w_115_2 : mxxMat1) (w_115_3 : mxxMat1) : Prop :=
  0 ≤ (48) ∧
  MxxIR.IterRuns (fun (i : Nat) (current next : mxxMat2 × mxxMat2 × Unit) => scope_955 backend hashModel params i_0 i (current.1, (current.2.1, (w_103_0, (w_103_1, ())))) next) (Int.toNat (48)) (w_106_0, (w_109_0, ())) (w_110_0, (w_110_1, ())) ∧
  0 ≤ 0 ∧
  0 < 1 ∧
  1 ≤ 1 ∧
  0 ≤ 0 ∧
  0 < 25 ∧
  25 ≤ 50 ∧
  MxxRuntime.sliceMatrix w_110_0 0 1 0 25 w_111_0 ∧
  0 ≤ 0 ∧
  0 < 1 ∧
  1 ≤ 1 ∧
  0 ≤ 25 ∧
  25 < 50 ∧
  50 ≤ 50 ∧
  MxxRuntime.sliceMatrix w_110_0 0 1 25 50 w_112_0 ∧
  0 ≤ 0 ∧
  0 < 1 ∧
  1 ≤ 1 ∧
  0 ≤ 0 ∧
  0 < 25 ∧
  25 ≤ 50 ∧
  MxxRuntime.sliceMatrix w_110_1 0 1 0 25 w_113_0 ∧
  0 ≤ 0 ∧
  0 < 1 ∧
  1 ≤ 1 ∧
  0 ≤ 25 ∧
  25 < 50 ∧
  50 ≤ 50 ∧
  MxxRuntime.sliceMatrix w_110_1 0 1 25 50 w_114_0 ∧
  0 ≤ (1) ∧
  MxxIR.IterRuns (fun (i : Nat) (current next : mxxMat1 × mxxMat1 × mxxMat1 × mxxMat1 × Unit) => scope_956 backend hashModel params i_0 i (current.1, (current.2.1, (current.2.2.1, (current.2.2.2.1, (w_48_0, (w_50_0, (w_52_0, (w_88_0, (w_88_1, (w_88_2, (w_88_3, (w_0_0, (w_28_2, (w_28_3, ())))))))))))))) next) (Int.toNat (1)) (w_111_0, (w_112_0, (w_113_0, (w_114_0, ())))) (w_115_0, (w_115_1, (w_115_2, (w_115_3, ()))))

abbrev parallel_generatedRoot_100.constraints_4 (backend : MxxRuntime.BackendContext) (hashModel : MxxRuntime.HashModel) (params : Params) (i_0 : Nat) (w_0_0 : ByteArray) (w_28_2 : Fin 16 → mxxMat1) (w_28_3 : Fin 16 → mxxMat1) (w_96_0 : mxxMat2) (w_96_1 : mxxMat2) (w_97_0 : mxxMat1) (w_98_0 : mxxMat1) (w_99_0 : mxxMat1) (w_100_0 : mxxMat1) (w_101_0 : mxxMat1) (w_102_0 : mxxMat1) (w_103_0 : Fin 50 → mxxMat2) (w_103_1 : Fin 50 → mxxMat2) (w_104_0 : mxxMat2) (w_105_0 : mxxMat2) (w_107_0 : mxxMat2) (w_108_0 : mxxMat2) : Prop :=
  0 < 25 ∧
  25 ≤ 50 ∧
  MxxRuntime.sliceMatrix w_96_0 0 1 0 25 w_97_0 ∧
  0 ≤ 0 ∧
  0 < 1 ∧
  1 ≤ 1 ∧
  0 ≤ 25 ∧
  25 < 50 ∧
  50 ≤ 50 ∧
  MxxRuntime.sliceMatrix w_96_0 0 1 25 50 w_98_0 ∧
  MxxRuntime.familyGetStatic w_28_2 (0) w_99_0 ∧
  MxxRuntime.familyGetStatic w_28_3 (0) w_100_0 ∧
  0 ≤ 0 ∧
  0 < 1 ∧
  1 ≤ 1 ∧
  0 ≤ 0 ∧
  0 < 25 ∧
  25 ≤ 50 ∧
  MxxRuntime.sliceMatrix w_96_1 0 1 0 25 w_101_0 ∧
  0 ≤ 0 ∧
  0 < 1 ∧
  1 ≤ 1 ∧
  0 ≤ 25 ∧
  25 < 50 ∧
  50 ≤ 50 ∧
  MxxRuntime.sliceMatrix w_96_1 0 1 25 50 w_102_0 ∧
  (50) = 50 ∧
  (∀ i : Fin 50, parallel_parallel_generatedRoot_100_103 backend hashModel params i_0 i (w_97_0, (w_0_0, (w_98_0, (w_99_0, (w_100_0, (w_101_0, (w_102_0, ()))))))) ((w_103_0 i), ((w_103_1 i), ()))) ∧
  MxxRuntime.familyGetStatic w_103_0 (0) w_104_0 ∧
  MxxRuntime.familyGetStatic w_103_0 (1) w_105_0 ∧
  MxxRuntime.familyGetStatic w_103_1 (0) w_107_0 ∧
  MxxRuntime.familyGetStatic w_103_1 (1) w_108_0

abbrev parallel_generatedRoot_100.constraints_3 (backend : MxxRuntime.BackendContext) (hashModel : MxxRuntime.HashModel) (params : Params) (i_0 : Nat) (w_0_0 : ByteArray) (w_48_0 : ByteArray) (w_56_0 : Fin 32 → Int) (w_24_2 : Fin 16 → mxxMat1) (w_24_3 : Fin 16 → mxxMat1) (w_55_0 : Int) (w_58_0 : Int) (w_83_0 : mxxMat2) (w_83_1 : mxxMat2) (w_84_0 : mxxMat1) (w_85_0 : mxxMat1) (w_86_0 : mxxMat1) (w_87_0 : mxxMat1) (w_88_0 : mxxMat1) (w_88_1 : mxxMat1) (w_88_2 : mxxMat1) (w_88_3 : mxxMat1) (w_89_0 : Fin 50 → mxxMat2) (w_89_1 : Fin 50 → mxxMat2) (w_90_0 : mxxMat2) (w_91_0 : mxxMat2) (w_92_0 : mxxMat2) (w_93_0 : mxxMat2) (w_94_0 : mxxMat2) (w_95_0 : mxxMat2) (w_96_0 : mxxMat2) (w_96_1 : mxxMat2) : Prop :=
  0 ≤ 25 ∧
  25 < 50 ∧
  50 ≤ 50 ∧
  MxxRuntime.sliceMatrix w_83_0 0 1 25 50 w_85_0 ∧
  0 ≤ 0 ∧
  0 < 1 ∧
  1 ≤ 1 ∧
  0 ≤ 0 ∧
  0 < 25 ∧
  25 ≤ 50 ∧
  MxxRuntime.sliceMatrix w_83_1 0 1 0 25 w_86_0 ∧
  0 ≤ 0 ∧
  0 < 1 ∧
  1 ≤ 1 ∧
  0 ≤ 25 ∧
  25 < 50 ∧
  50 ≤ 50 ∧
  MxxRuntime.sliceMatrix w_83_1 0 1 25 50 w_87_0 ∧
  0 ≤ (1) ∧
  MxxIR.IterRuns (fun (i : Nat) (current next : mxxMat1 × mxxMat1 × mxxMat1 × mxxMat1 × Unit) => sequential_parallel_generatedRoot_100_88 backend hashModel params i_0 i (current.1, (current.2.1, (current.2.2.1, (current.2.2.2.1, (w_48_0, (w_56_0, (w_58_0, (w_0_0, (w_24_2, (w_24_3, ())))))))))) next) (Int.toNat (1)) (w_84_0, (w_85_0, (w_86_0, (w_87_0, ())))) (w_88_0, (w_88_1, (w_88_2, (w_88_3, ())))) ∧
  (50) = 50 ∧
  (∀ i : Fin 50, parallel_parallel_generatedRoot_100_89 backend hashModel params i_0 i (w_48_0, (w_55_0, (w_88_0, (w_88_1, (w_88_2, (w_88_3, ())))))) ((w_89_0 i), ((w_89_1 i), ()))) ∧
  MxxRuntime.familyGetStatic w_89_0 (0) w_90_0 ∧
  MxxRuntime.familyGetStatic w_89_0 (1) w_91_0 ∧
  MxxRuntime.familyGetStatic w_89_1 (0) w_93_0 ∧
  MxxRuntime.familyGetStatic w_89_1 (1) w_94_0 ∧
  0 ≤ (48) ∧
  MxxIR.IterRuns (fun (i : Nat) (current next : mxxMat2 × mxxMat2 × Unit) => sequential_parallel_generatedRoot_100_96 backend hashModel params i_0 i (current.1, (current.2.1, (w_89_0, (w_89_1, ())))) next) (Int.toNat (48)) (w_92_0, (w_95_0, ())) (w_96_0, (w_96_1, ())) ∧
  0 ≤ 0 ∧
  0 < 1 ∧
  1 ≤ 1 ∧
  0 ≤ 0

abbrev parallel_generatedRoot_100.constraints_2 (backend : MxxRuntime.BackendContext) (hashModel : MxxRuntime.HashModel) (params : Params) (i_0 : Nat) (w_0_0 : ByteArray) (w_69_1 : mxxMat2) (w_70_0 : mxxMat1) (w_71_0 : mxxMat1) (w_72_0 : mxxMat1) (w_73_0 : mxxMat1) (w_74_0 : mxxMat1) (w_75_0 : mxxMat1) (w_76_0 : Fin 50 → mxxMat2) (w_76_1 : Fin 50 → mxxMat2) (w_77_0 : mxxMat2) (w_78_0 : mxxMat2) (w_79_0 : mxxMat2) (w_80_0 : mxxMat2) (w_81_0 : mxxMat2) (w_82_0 : mxxMat2) (w_83_0 : mxxMat2) (w_83_1 : mxxMat2) (w_84_0 : mxxMat1) : Prop :=
  0 ≤ 0 ∧
  0 < 1 ∧
  1 ≤ 1 ∧
  0 ≤ 0 ∧
  0 < 25 ∧
  25 ≤ 50 ∧
  MxxRuntime.sliceMatrix w_69_1 0 1 0 25 w_74_0 ∧
  0 ≤ 0 ∧
  0 < 1 ∧
  1 ≤ 1 ∧
  0 ≤ 25 ∧
  25 < 50 ∧
  50 ≤ 50 ∧
  MxxRuntime.sliceMatrix w_69_1 0 1 25 50 w_75_0 ∧
  (50) = 50 ∧
  (∀ i : Fin 50, parallel_parallel_generatedRoot_100_76 backend hashModel params i_0 i (w_70_0, (w_0_0, (w_71_0, (w_72_0, (w_73_0, (w_74_0, (w_75_0, ()))))))) ((w_76_0 i), ((w_76_1 i), ()))) ∧
  MxxRuntime.familyGetStatic w_76_0 (0) w_77_0 ∧
  MxxRuntime.familyGetStatic w_76_0 (1) w_78_0 ∧
  MxxRuntime.familyGetStatic w_76_1 (0) w_80_0 ∧
  MxxRuntime.familyGetStatic w_76_1 (1) w_81_0 ∧
  0 ≤ (48) ∧
  MxxIR.IterRuns (fun (i : Nat) (current next : mxxMat2 × mxxMat2 × Unit) => sequential_parallel_generatedRoot_100_83 backend hashModel params i_0 i (current.1, (current.2.1, (w_76_0, (w_76_1, ())))) next) (Int.toNat (48)) (w_79_0, (w_82_0, ())) (w_83_0, (w_83_1, ())) ∧
  0 ≤ 0 ∧
  0 < 1 ∧
  1 ≤ 1 ∧
  0 ≤ 0 ∧
  0 < 25 ∧
  25 ≤ 50 ∧
  MxxRuntime.sliceMatrix w_83_0 0 1 0 25 w_84_0 ∧
  0 ≤ 0 ∧
  0 < 1 ∧
  1 ≤ 1

abbrev parallel_generatedRoot_100.constraints_1 (backend : MxxRuntime.BackendContext) (hashModel : MxxRuntime.HashModel) (params : Params) (i_0 : Nat) (w_0_0 : ByteArray) (w_1_0 : mxxMat3) (w_41_0 : Fin 176000 → Int) (w_48_0 : ByteArray) (w_50_0 : Fin 32 → Int) (w_56_0 : Fin 32 → Int) (w_24_2 : Fin 16 → mxxMat1) (w_24_3 : Fin 16 → mxxMat1) (w_43_0 : Int) (w_44_0 : Fin 88000 → mxxMat1) (w_44_1 : Fin 88000 → mxxMat1) (w_44_2 : Fin 88000 → mxxMat1) (w_44_3 : Fin 88000 → mxxMat1) (w_54_0 : Int) (w_55_0 : Int) (w_60_0 : Int) (w_61_0 : Int) (w_62_0 : Fin 50 → mxxMat2) (w_62_1 : Fin 50 → mxxMat2) (w_63_0 : mxxMat2) (w_64_0 : mxxMat2) (w_65_0 : mxxMat2) (w_66_0 : mxxMat2) (w_67_0 : mxxMat2) (w_68_0 : mxxMat2) (w_69_0 : mxxMat2) (w_69_1 : mxxMat2) (w_70_0 : mxxMat1) (w_71_0 : mxxMat1) (w_72_0 : mxxMat1) (w_73_0 : mxxMat1) : Prop :=
  (88000) = 88000 ∧
  (∀ i : Fin 88000, parallel_parallel_generatedRoot_100_44 backend hashModel params i_0 i (w_0_0, (w_1_0, (w_41_0, (w_43_0, ())))) ((w_44_0 i), ((w_44_1 i), ((w_44_2 i), ((w_44_3 i), ()))))) ∧
  0 ≤ w_54_0 ∧
  w_54_0 < 32 ∧
  MxxRuntime.familyGetDynamic w_50_0 w_54_0 w_55_0 ∧
  0 ≤ w_60_0 ∧
  w_60_0 < 32 ∧
  MxxRuntime.familyGetDynamic w_56_0 w_60_0 w_61_0 ∧
  (50) = 50 ∧
  (∀ i : Fin 50, parallel_parallel_generatedRoot_100_62 backend hashModel params i_0 i (w_48_0, (w_61_0, ())) ((w_62_0 i), ((w_62_1 i), ()))) ∧
  MxxRuntime.familyGetStatic w_62_0 (0) w_63_0 ∧
  MxxRuntime.familyGetStatic w_62_0 (1) w_64_0 ∧
  MxxRuntime.familyGetStatic w_62_1 (0) w_66_0 ∧
  MxxRuntime.familyGetStatic w_62_1 (1) w_67_0 ∧
  0 ≤ (48) ∧
  MxxIR.IterRuns (fun (i : Nat) (current next : mxxMat2 × mxxMat2 × Unit) => sequential_parallel_generatedRoot_100_69 backend hashModel params i_0 i (current.1, (current.2.1, (w_62_0, (w_62_1, ())))) next) (Int.toNat (48)) (w_65_0, (w_68_0, ())) (w_69_0, (w_69_1, ())) ∧
  0 ≤ 0 ∧
  0 < 1 ∧
  1 ≤ 1 ∧
  0 ≤ 0 ∧
  0 < 25 ∧
  25 ≤ 50 ∧
  MxxRuntime.sliceMatrix w_69_0 0 1 0 25 w_70_0 ∧
  0 ≤ 0 ∧
  0 < 1 ∧
  1 ≤ 1 ∧
  0 ≤ 25 ∧
  25 < 50 ∧
  50 ≤ 50 ∧
  MxxRuntime.sliceMatrix w_69_0 0 1 25 50 w_71_0 ∧
  MxxRuntime.familyGetStatic w_24_2 (0) w_72_0 ∧
  MxxRuntime.familyGetStatic w_24_3 (0) w_73_0

abbrev parallel_generatedRoot_100.constraints_0 (backend : MxxRuntime.BackendContext) (hashModel : MxxRuntime.HashModel) (params : Params) (i_0 : Nat) (w_0_0 : ByteArray) (w_1_0 : mxxMat3) (w_2_0 : Fin 8 → Int) (w_14_0 : Fin 2 → Int) (w_19_0 : Fin 32 → Int) (w_25_0 : Fin 32 → Int) (w_29_0 : Fin 35200 → Int) (w_33_0 : Fin 35200 → Int) (w_37_0 : Fin 176000 → Int) (w_4_0 : Int) (w_5_0 : Int) (w_6_0 : Fin 4 → Int) (w_7_0 : Fin 4 → mxxMat1) (w_7_1 : Fin 4 → mxxMat1) (w_7_2 : Fin 4 → mxxMat1) (w_7_3 : Fin 4 → mxxMat1) (w_8_0 : Fin 8 → mxxMat1) (w_8_1 : Fin 8 → mxxMat1) (w_8_2 : Fin 8 → mxxMat1) (w_8_3 : Fin 8 → mxxMat1) (w_9_0 : Fin 8 → mxxMat1) (w_9_1 : Fin 8 → mxxMat1) (w_9_2 : Fin 8 → mxxMat1) (w_9_3 : Fin 8 → mxxMat1) (w_10_0 : Fin 8 → mxxMat1) (w_10_1 : Fin 8 → mxxMat1) (w_10_2 : Fin 8 → mxxMat1) (w_10_3 : Fin 8 → mxxMat1) (w_11_0 : Fin 8 → mxxMat1) (w_11_1 : Fin 8 → mxxMat1) (w_11_2 : Fin 8 → mxxMat1) (w_11_3 : Fin 8 → mxxMat1) (w_12_0 : Fin 7 → mxxMat1) (w_12_1 : Fin 7 → mxxMat1) (w_12_2 : Fin 7 → mxxMat1) (w_12_3 : Fin 7 → mxxMat1) (w_13_0 : Fin 8 → mxxMat1) (w_13_1 : Fin 8 → mxxMat1) (w_13_2 : Fin 8 → mxxMat1) (w_13_3 : Fin 8 → mxxMat1) (w_16_0 : Int) (w_17_0 : Fin 1 → mxxMat3) (w_18_0 : Fin 1 → mxxMat1) (w_18_1 : Fin 1 → mxxMat1) (w_18_2 : Fin 1 → mxxMat1) (w_18_3 : Fin 1 → mxxMat1) (w_20_0 : Int) (w_23_0 : Int) (w_24_0 : Fin 16 → mxxMat1) (w_24_1 : Fin 16 → mxxMat1) (w_24_2 : Fin 16 → mxxMat1) (w_24_3 : Fin 16 → mxxMat1) (w_27_0 : Int) (w_28_0 : Fin 16 → mxxMat1) (w_28_1 : Fin 16 → mxxMat1) (w_28_2 : Fin 16 → mxxMat1) (w_28_3 : Fin 16 → mxxMat1) (w_31_0 : Int) (w_32_0 : Fin 17600 → mxxMat1) (w_32_1 : Fin 17600 → mxxMat1) (w_32_2 : Fin 17600 → mxxMat1) (w_32_3 : Fin 17600 → mxxMat1) (w_35_0 : Int) (w_36_0 : Fin 17600 → mxxMat1) (w_36_1 : Fin 17600 → mxxMat1) (w_36_2 : Fin 17600 → mxxMat1) (w_36_3 : Fin 17600 → mxxMat1) (w_39_0 : Int) (w_40_0 : Fin 88000 → mxxMat1) (w_40_1 : Fin 88000 → mxxMat1) (w_40_2 : Fin 88000 → mxxMat1) (w_40_3 : Fin 88000 → mxxMat1) : Prop :=
  w_4_0 ≠ 0 ∧
  (4) = 4 ∧
  (∀ i : Fin 4, parallel_parallel_generatedRoot_100_6 backend hashModel params i_0 i (w_2_0, (w_5_0, ())) (w_6_0 i)) ∧
  (4) = 4 ∧
  (∀ i : Fin 4, parallel_parallel_generatedRoot_100_7 backend hashModel params i_0 i (w_0_0, (w_1_0, (w_6_0, ()))) ((w_7_0 i), ((w_7_1 i), ((w_7_2 i), ((w_7_3 i), ()))))) ∧
  (8) = 8 ∧
  (∀ i : Fin 8, parallel_parallel_generatedRoot_100_8 backend hashModel params i_0 i (w_0_0, (w_1_0, ())) ((w_8_0 i), ((w_8_1 i), ((w_8_2 i), ((w_8_3 i), ()))))) ∧
  (8) = 8 ∧
  (∀ i : Fin 8, parallel_parallel_generatedRoot_100_9 backend hashModel params i_0 i (w_0_0, (w_1_0, ())) ((w_9_0 i), ((w_9_1 i), ((w_9_2 i), ((w_9_3 i), ()))))) ∧
  (8) = 8 ∧
  (∀ i : Fin 8, parallel_parallel_generatedRoot_100_10 backend hashModel params i_0 i (w_0_0, (w_1_0, ())) ((w_10_0 i), ((w_10_1 i), ((w_10_2 i), ((w_10_3 i), ()))))) ∧
  (8) = 8 ∧
  (∀ i : Fin 8, parallel_parallel_generatedRoot_100_11 backend hashModel params i_0 i (w_0_0, (w_1_0, ())) ((w_11_0 i), ((w_11_1 i), ((w_11_2 i), ((w_11_3 i), ()))))) ∧
  (7) = 7 ∧
  (∀ i : Fin 7, parallel_parallel_generatedRoot_100_12 backend hashModel params i_0 i (w_0_0, (w_1_0, ())) ((w_12_0 i), ((w_12_1 i), ((w_12_2 i), ((w_12_3 i), ()))))) ∧
  (8) = 8 ∧
  (∀ i : Fin 8, parallel_parallel_generatedRoot_100_13 backend hashModel params i_0 i (w_0_0, (w_1_0, ())) ((w_13_0 i), ((w_13_1 i), ((w_13_2 i), ((w_13_3 i), ()))))) ∧
  (1) = 1 ∧
  (∀ i : Fin 1, parallel_parallel_generatedRoot_100_17 backend hashModel params i_0 i (w_14_0, (w_16_0, ())) (w_17_0 i)) ∧
  (1) = 1 ∧
  (∀ i : Fin 1, parallel_parallel_generatedRoot_100_18 backend hashModel params i_0 i (w_0_0, (w_1_0, ((w_17_0 i), ()))) ((w_18_0 i), ((w_18_1 i), ((w_18_2 i), ((w_18_3 i), ()))))) ∧
  w_20_0 ≠ 0 ∧
  (16) = 16 ∧
  (∀ i : Fin 16, parallel_parallel_generatedRoot_100_24 backend hashModel params i_0 i (w_0_0, (w_1_0, (w_19_0, (w_23_0, ())))) ((w_24_0 i), ((w_24_1 i), ((w_24_2 i), ((w_24_3 i), ()))))) ∧
  (16) = 16 ∧
  (∀ i : Fin 16, parallel_parallel_generatedRoot_100_28 backend hashModel params i_0 i (w_0_0, (w_1_0, (w_25_0, (w_27_0, ())))) ((w_28_0 i), ((w_28_1 i), ((w_28_2 i), ((w_28_3 i), ()))))) ∧
  (17600) = 17600 ∧
  (∀ i : Fin 17600, parallel_parallel_generatedRoot_100_32 backend hashModel params i_0 i (w_0_0, (w_1_0, (w_29_0, (w_31_0, ())))) ((w_32_0 i), ((w_32_1 i), ((w_32_2 i), ((w_32_3 i), ()))))) ∧
  (17600) = 17600 ∧
  (∀ i : Fin 17600, parallel_parallel_generatedRoot_100_36 backend hashModel params i_0 i (w_0_0, (w_1_0, (w_33_0, (w_35_0, ())))) ((w_36_0 i), ((w_36_1 i), ((w_36_2 i), ((w_36_3 i), ()))))) ∧
  (88000) = 88000 ∧
  (∀ i : Fin 88000, parallel_parallel_generatedRoot_100_40 backend hashModel params i_0 i (w_0_0, (w_1_0, (w_37_0, (w_39_0, ())))) ((w_40_0 i), ((w_40_1 i), ((w_40_2 i), ((w_40_3 i), ())))))

abbrev parallel_generatedRoot_100.body (backend : MxxRuntime.BackendContext) (hashModel : MxxRuntime.HashModel) (params : Params) (i_0 : Nat) (inputs : (parallel_generatedRoot_100.InputType)) (outputs : (parallel_generatedRoot_100.OutputType)) (witness : parallel_generatedRoot_100.Witness) : Prop :=
  let _params := params
  let _backend := backend
  let w_0_0 : ByteArray := inputs.1
  let w_1_0 : mxxMat3 := inputs.2.1
  let w_2_0 : Fin 8 → Int := inputs.2.2.1
  let w_14_0 : Fin 2 → Int := inputs.2.2.2.1
  let w_19_0 : Fin 32 → Int := inputs.2.2.2.2.1
  let w_25_0 : Fin 32 → Int := inputs.2.2.2.2.2.1
  let w_29_0 : Fin 35200 → Int := inputs.2.2.2.2.2.2.1
  let w_33_0 : Fin 35200 → Int := inputs.2.2.2.2.2.2.2.1
  let w_37_0 : Fin 176000 → Int := inputs.2.2.2.2.2.2.2.2.1
  let w_41_0 : Fin 176000 → Int := inputs.2.2.2.2.2.2.2.2.2.1
  let w_45_0 : Fin 1 → mxxMat0 := inputs.2.2.2.2.2.2.2.2.2.2.1
  let w_46_0 : Fin 1 → MxxRuntime.TrapdoorValue (mxxMat0) Unit := inputs.2.2.2.2.2.2.2.2.2.2.2.1
  let w_48_0 : ByteArray := inputs.2.2.2.2.2.2.2.2.2.2.2.2.1
  let w_50_0 : Fin 32 → Int := inputs.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  let w_56_0 : Fin 32 → Int := inputs.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  let w_119_0 : ByteArray := inputs.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  let w_120_0 : Fin 35200 → Int := inputs.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  let w_123_0 : Fin 35200 → Int := inputs.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  let w_126_0 : Fin 176000 → Int := inputs.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  let w_129_0 : Fin 176000 → Int := inputs.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  let w_133_0 : ByteArray := inputs.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  let w_135_0 : ByteArray := inputs.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  let w_182_0 : ByteArray := inputs.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  let w_183_0 : Fin 2 → mxxMat1 := inputs.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  let w_184_0 : Fin 2 → mxxMat1 := inputs.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  let w_185_0 : Fin 2 → mxxMat1 := inputs.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  let w_186_0 : Fin 2 → mxxMat1 := inputs.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  let w_188_0 : ByteArray := inputs.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  let w_189_0 : Fin 16 → mxxMat1 := inputs.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  let w_190_0 : Fin 16 → mxxMat1 := inputs.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  let w_191_0 : Fin 16 → mxxMat1 := inputs.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  let w_192_0 : Fin 16 → mxxMat1 := inputs.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  let w_194_0 : ByteArray := inputs.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  let w_3_0 : Int := (Int.ofNat i_0)
  let w_4_0 : Int := 2
  let w_5_0 : Int := (w_3_0 / w_4_0)
  let w_6_0 := witness.w_6_0
  let w_7_0 := witness.w_7_0
  let w_7_1 := witness.w_7_1
  let w_7_2 := witness.w_7_2
  let w_7_3 := witness.w_7_3
  let w_8_0 := witness.w_8_0
  let w_8_1 := witness.w_8_1
  let w_8_2 := witness.w_8_2
  let w_8_3 := witness.w_8_3
  let w_9_0 := witness.w_9_0
  let w_9_1 := witness.w_9_1
  let w_9_2 := witness.w_9_2
  let w_9_3 := witness.w_9_3
  let w_10_0 := witness.w_10_0
  let w_10_1 := witness.w_10_1
  let w_10_2 := witness.w_10_2
  let w_10_3 := witness.w_10_3
  let w_11_0 := witness.w_11_0
  let w_11_1 := witness.w_11_1
  let w_11_2 := witness.w_11_2
  let w_11_3 := witness.w_11_3
  let w_12_0 := witness.w_12_0
  let w_12_1 := witness.w_12_1
  let w_12_2 := witness.w_12_2
  let w_12_3 := witness.w_12_3
  let w_13_0 := witness.w_13_0
  let w_13_1 := witness.w_13_1
  let w_13_2 := witness.w_13_2
  let w_13_3 := witness.w_13_3
  let w_15_0 : Int := 1
  let w_16_0 : Int := (w_5_0 * w_15_0)
  let w_17_0 := witness.w_17_0
  let w_18_0 := witness.w_18_0
  let w_18_1 := witness.w_18_1
  let w_18_2 := witness.w_18_2
  let w_18_3 := witness.w_18_3
  let w_20_0 : Int := 2
  let w_21_0 : Int := (w_3_0 % w_20_0)
  let w_22_0 : Int := 16
  let w_23_0 : Int := (w_21_0 * w_22_0)
  let w_24_0 := witness.w_24_0
  let w_24_1 := witness.w_24_1
  let w_24_2 := witness.w_24_2
  let w_24_3 := witness.w_24_3
  let w_26_0 : Int := 16
  let w_27_0 : Int := (w_21_0 * w_26_0)
  let w_28_0 := witness.w_28_0
  let w_28_1 := witness.w_28_1
  let w_28_2 := witness.w_28_2
  let w_28_3 := witness.w_28_3
  let w_30_0 : Int := 17600
  let w_31_0 : Int := (w_21_0 * w_30_0)
  let w_32_0 := witness.w_32_0
  let w_32_1 := witness.w_32_1
  let w_32_2 := witness.w_32_2
  let w_32_3 := witness.w_32_3
  let w_34_0 : Int := 17600
  let w_35_0 : Int := (w_21_0 * w_34_0)
  let w_36_0 := witness.w_36_0
  let w_36_1 := witness.w_36_1
  let w_36_2 := witness.w_36_2
  let w_36_3 := witness.w_36_3
  let w_38_0 : Int := 88000
  let w_39_0 : Int := (w_21_0 * w_38_0)
  let w_40_0 := witness.w_40_0
  let w_40_1 := witness.w_40_1
  let w_40_2 := witness.w_40_2
  let w_40_3 := witness.w_40_3
  let w_42_0 : Int := 88000
  let w_43_0 : Int := (w_21_0 * w_42_0)
  let w_44_0 := witness.w_44_0
  let w_44_1 := witness.w_44_1
  let w_44_2 := witness.w_44_2
  let w_44_3 := witness.w_44_3
  let w_47_0 : mxxMat1 := (0 : mxxMat1)
  let w_49_0 : mxxMat1 := (0 : mxxMat1)
  let w_51_0 : Int := 16
  let w_52_0 : Int := (w_21_0 * w_51_0)
  let w_53_0 : Int := 0
  let w_54_0 : Int := (w_52_0 + w_53_0)
  let w_55_0 := witness.w_55_0
  let w_57_0 : Int := 16
  let w_58_0 : Int := (w_21_0 * w_57_0)
  let w_59_0 : Int := 0
  let w_60_0 : Int := (w_58_0 + w_59_0)
  let w_61_0 := witness.w_61_0
  let w_62_0 := witness.w_62_0
  let w_62_1 := witness.w_62_1
  let w_63_0 := witness.w_63_0
  let w_64_0 := witness.w_64_0
  let w_65_0 : mxxMat2 := MxxRuntime.matrixAdd w_63_0 w_64_0
  let w_66_0 := witness.w_66_0
  let w_67_0 := witness.w_67_0
  let w_68_0 : mxxMat2 := MxxRuntime.matrixAdd w_66_0 w_67_0
  let w_69_0 := witness.w_69_0
  let w_69_1 := witness.w_69_1
  let w_70_0 := witness.w_70_0
  let w_71_0 := witness.w_71_0
  let w_72_0 := witness.w_72_0
  let w_73_0 := witness.w_73_0
  let w_74_0 := witness.w_74_0
  let w_75_0 := witness.w_75_0
  let w_76_0 := witness.w_76_0
  let w_76_1 := witness.w_76_1
  let w_77_0 := witness.w_77_0
  let w_78_0 := witness.w_78_0
  let w_79_0 : mxxMat2 := MxxRuntime.matrixAdd w_77_0 w_78_0
  let w_80_0 := witness.w_80_0
  let w_81_0 := witness.w_81_0
  let w_82_0 : mxxMat2 := MxxRuntime.matrixAdd w_80_0 w_81_0
  let w_83_0 := witness.w_83_0
  let w_83_1 := witness.w_83_1
  let w_84_0 := witness.w_84_0
  let w_85_0 := witness.w_85_0
  let w_86_0 := witness.w_86_0
  let w_87_0 := witness.w_87_0
  let w_88_0 := witness.w_88_0
  let w_88_1 := witness.w_88_1
  let w_88_2 := witness.w_88_2
  let w_88_3 := witness.w_88_3
  let w_89_0 := witness.w_89_0
  let w_89_1 := witness.w_89_1
  let w_90_0 := witness.w_90_0
  let w_91_0 := witness.w_91_0
  let w_92_0 : mxxMat2 := MxxRuntime.matrixAdd w_90_0 w_91_0
  let w_93_0 := witness.w_93_0
  let w_94_0 := witness.w_94_0
  let w_95_0 : mxxMat2 := MxxRuntime.matrixAdd w_93_0 w_94_0
  let w_96_0 := witness.w_96_0
  let w_96_1 := witness.w_96_1
  let w_97_0 := witness.w_97_0
  let w_98_0 := witness.w_98_0
  let w_99_0 := witness.w_99_0
  let w_100_0 := witness.w_100_0
  let w_101_0 := witness.w_101_0
  let w_102_0 := witness.w_102_0
  let w_103_0 := witness.w_103_0
  let w_103_1 := witness.w_103_1
  let w_104_0 := witness.w_104_0
  let w_105_0 := witness.w_105_0
  let w_106_0 : mxxMat2 := MxxRuntime.matrixAdd w_104_0 w_105_0
  let w_107_0 := witness.w_107_0
  let w_108_0 := witness.w_108_0
  let w_109_0 : mxxMat2 := MxxRuntime.matrixAdd w_107_0 w_108_0
  let w_110_0 := witness.w_110_0
  let w_110_1 := witness.w_110_1
  let w_111_0 := witness.w_111_0
  let w_112_0 := witness.w_112_0
  let w_113_0 := witness.w_113_0
  let w_114_0 := witness.w_114_0
  let w_115_0 := witness.w_115_0
  let w_115_1 := witness.w_115_1
  let w_115_2 := witness.w_115_2
  let w_115_3 := witness.w_115_3
  let w_116_0 := witness.w_116_0
  let w_116_1 := witness.w_116_1
  let w_116_2 := witness.w_116_2
  let w_116_3 := witness.w_116_3
  let w_117_0 := witness.w_117_0
  let w_117_1 := witness.w_117_1
  let w_117_2 := witness.w_117_2
  let w_117_3 := witness.w_117_3
  let w_118_0 := witness.w_118_0
  let w_118_1 := witness.w_118_1
  let w_118_2 := witness.w_118_2
  let w_118_3 := witness.w_118_3
  let w_121_0 : Int := 17600
  let w_122_0 : Int := (w_21_0 * w_121_0)
  let w_124_0 : Int := 17600
  let w_125_0 : Int := (w_21_0 * w_124_0)
  let w_127_0 : Int := 88000
  let w_128_0 : Int := (w_21_0 * w_127_0)
  let w_130_0 : Int := 88000
  let w_131_0 : Int := (w_21_0 * w_130_0)
  let w_132_0 := witness.w_132_0
  let w_134_0 := witness.w_134_0
  let w_136_0 : mxxMat1 := (0 : mxxMat1)
  let w_137_0 := witness.w_137_0
  let w_138_0 : Bool := decide ((w_21_0 / (2 ^ (Int.toNat (0)))) % 2 = 1)
  let w_139_0 : Int := if w_138_0 then 1 else 0
  let w_140_0 : Int := 1
  let w_141_0 : Int := 0
  let w_142_0 : Int := 0
  let w_143_0 := witness.w_143_0
  let w_143_1 := witness.w_143_1
  let w_144_0 : Int := (w_139_0 * w_143_1)
  let w_145_0 : Int := 2
  let w_146_0 : Int := (w_144_0 * w_145_0)
  let w_147_0 : mxxMat1 := MxxRuntime.multiplyMonomial w_137_0 w_146_0
  let w_148_0 := witness.w_148_0
  let w_149_0 : mxxMat1 := MxxRuntime.multiplyMonomial w_148_0 w_146_0
  let w_150_0 := witness.w_150_0
  let w_151_0 : mxxMat1 := MxxRuntime.multiplyMonomial w_150_0 w_146_0
  let w_152_0 := witness.w_152_0
  let w_153_0 : mxxMat1 := MxxRuntime.multiplyMonomial w_152_0 w_146_0
  let w_154_0 := witness.w_154_0
  let w_154_1 := witness.w_154_1
  let w_155_0 := witness.w_155_0
  let w_156_0 := witness.w_156_0
  let w_157_0 : mxxMat2 := MxxRuntime.matrixAdd w_155_0 w_156_0
  let w_158_0 := witness.w_158_0
  let w_159_0 := witness.w_159_0
  let w_160_0 : mxxMat2 := MxxRuntime.matrixAdd w_158_0 w_159_0
  let w_161_0 := witness.w_161_0
  let w_161_1 := witness.w_161_1
  let w_162_0 := witness.w_162_0
  let w_163_0 := witness.w_163_0
  let w_164_0 := witness.w_164_0
  let w_165_0 := witness.w_165_0
  let w_166_0 := witness.w_166_0
  let w_167_0 := witness.w_167_0
  let w_168_0 := witness.w_168_0
  let w_168_1 := witness.w_168_1
  let w_169_0 := witness.w_169_0
  let w_170_0 := witness.w_170_0
  let w_171_0 : mxxMat2 := MxxRuntime.matrixAdd w_169_0 w_170_0
  let w_172_0 := witness.w_172_0
  let w_173_0 := witness.w_173_0
  let w_174_0 : mxxMat2 := MxxRuntime.matrixAdd w_172_0 w_173_0
  let w_175_0 := witness.w_175_0
  let w_175_1 := witness.w_175_1
  let w_176_0 := witness.w_176_0
  let w_177_0 := witness.w_177_0
  let w_178_0 := witness.w_178_0
  let w_179_0 := witness.w_179_0
  let w_180_0 := witness.w_180_0
  let w_180_1 := witness.w_180_1
  let w_180_2 := witness.w_180_2
  let w_180_3 := witness.w_180_3
  let w_181_0 := witness.w_181_0
  let w_187_0 := witness.w_187_0
  let w_193_0 := witness.w_193_0
  let w_195_0 := witness.w_195_0
  let w_196_0 := witness.w_196_0
  let w_197_0 := witness.w_197_0
  parallel_generatedRoot_100.constraints_0 backend hashModel params i_0 w_0_0 w_1_0 w_2_0 w_14_0 w_19_0 w_25_0 w_29_0 w_33_0 w_37_0 w_4_0 w_5_0 w_6_0 w_7_0 w_7_1 w_7_2 w_7_3 w_8_0 w_8_1 w_8_2 w_8_3 w_9_0 w_9_1 w_9_2 w_9_3 w_10_0 w_10_1 w_10_2 w_10_3 w_11_0 w_11_1 w_11_2 w_11_3 w_12_0 w_12_1 w_12_2 w_12_3 w_13_0 w_13_1 w_13_2 w_13_3 w_16_0 w_17_0 w_18_0 w_18_1 w_18_2 w_18_3 w_20_0 w_23_0 w_24_0 w_24_1 w_24_2 w_24_3 w_27_0 w_28_0 w_28_1 w_28_2 w_28_3 w_31_0 w_32_0 w_32_1 w_32_2 w_32_3 w_35_0 w_36_0 w_36_1 w_36_2 w_36_3 w_39_0 w_40_0 w_40_1 w_40_2 w_40_3 ∧
    parallel_generatedRoot_100.constraints_1 backend hashModel params i_0 w_0_0 w_1_0 w_41_0 w_48_0 w_50_0 w_56_0 w_24_2 w_24_3 w_43_0 w_44_0 w_44_1 w_44_2 w_44_3 w_54_0 w_55_0 w_60_0 w_61_0 w_62_0 w_62_1 w_63_0 w_64_0 w_65_0 w_66_0 w_67_0 w_68_0 w_69_0 w_69_1 w_70_0 w_71_0 w_72_0 w_73_0 ∧
    parallel_generatedRoot_100.constraints_2 backend hashModel params i_0 w_0_0 w_69_1 w_70_0 w_71_0 w_72_0 w_73_0 w_74_0 w_75_0 w_76_0 w_76_1 w_77_0 w_78_0 w_79_0 w_80_0 w_81_0 w_82_0 w_83_0 w_83_1 w_84_0 ∧
    parallel_generatedRoot_100.constraints_3 backend hashModel params i_0 w_0_0 w_48_0 w_56_0 w_24_2 w_24_3 w_55_0 w_58_0 w_83_0 w_83_1 w_84_0 w_85_0 w_86_0 w_87_0 w_88_0 w_88_1 w_88_2 w_88_3 w_89_0 w_89_1 w_90_0 w_91_0 w_92_0 w_93_0 w_94_0 w_95_0 w_96_0 w_96_1 ∧
    parallel_generatedRoot_100.constraints_4 backend hashModel params i_0 w_0_0 w_28_2 w_28_3 w_96_0 w_96_1 w_97_0 w_98_0 w_99_0 w_100_0 w_101_0 w_102_0 w_103_0 w_103_1 w_104_0 w_105_0 w_107_0 w_108_0 ∧
    parallel_generatedRoot_100.constraints_5 backend hashModel params i_0 w_0_0 w_48_0 w_50_0 w_28_2 w_28_3 w_52_0 w_88_0 w_88_1 w_88_2 w_88_3 w_103_0 w_103_1 w_106_0 w_109_0 w_110_0 w_110_1 w_111_0 w_112_0 w_113_0 w_114_0 w_115_0 w_115_1 w_115_2 w_115_3 ∧
    parallel_generatedRoot_100.constraints_6 backend hashModel params i_0 w_0_0 w_45_0 w_46_0 w_48_0 w_50_0 w_56_0 w_119_0 w_120_0 w_123_0 w_126_0 w_129_0 w_133_0 w_8_0 w_8_1 w_8_2 w_8_3 w_9_0 w_9_1 w_9_2 w_9_3 w_10_0 w_10_1 w_10_2 w_10_3 w_11_0 w_11_1 w_11_2 w_11_3 w_13_0 w_13_1 w_13_2 w_13_3 w_24_2 w_24_3 w_28_2 w_28_3 w_32_2 w_32_3 w_36_2 w_36_3 w_40_2 w_40_3 w_44_2 w_44_3 w_47_0 w_49_0 w_52_0 w_58_0 w_115_0 w_115_1 w_115_2 w_115_3 w_116_0 w_116_1 w_116_2 w_116_3 w_117_0 w_117_1 w_117_2 w_117_3 w_118_0 w_118_1 w_118_2 w_118_3 w_122_0 w_125_0 w_128_0 w_131_0 w_132_0 w_134_0 w_137_0 w_140_0 w_141_0 w_142_0 w_143_0 w_143_1 w_147_0 w_148_0 w_149_0 w_150_0 w_151_0 w_152_0 w_153_0 w_154_0 w_154_1 w_155_0 w_156_0 w_157_0 w_158_0 w_159_0 w_160_0 w_161_0 w_161_1 ∧
    parallel_generatedRoot_100.constraints_7 backend hashModel params i_0 w_0_0 w_18_2 w_18_3 w_161_0 w_161_1 w_162_0 w_163_0 w_164_0 w_165_0 w_166_0 w_167_0 w_168_0 w_168_1 w_169_0 w_170_0 w_172_0 ∧
    parallel_generatedRoot_100.constraints_8 backend hashModel params i_0 w_168_0 w_168_1 w_171_0 w_173_0 w_174_0 w_175_0 w_175_1 w_176_0 w_177_0 w_178_0 w_179_0 ∧
    parallel_generatedRoot_100.constraints_9 backend hashModel params i_0 w_0_0 w_45_0 w_46_0 w_48_0 w_120_0 w_123_0 w_126_0 w_129_0 w_135_0 w_182_0 w_183_0 w_184_0 w_185_0 w_186_0 w_188_0 w_189_0 w_190_0 w_191_0 w_192_0 w_194_0 w_5_0 w_7_0 w_7_1 w_7_2 w_7_3 w_8_0 w_8_1 w_8_2 w_8_3 w_9_0 w_9_1 w_9_2 w_9_3 w_10_0 w_10_1 w_10_2 w_10_3 w_11_0 w_11_1 w_11_2 w_11_3 w_12_0 w_12_1 w_12_2 w_12_3 w_13_0 w_13_1 w_13_2 w_13_3 w_18_2 w_18_3 w_21_0 w_24_2 w_24_3 w_28_2 w_28_3 w_32_2 w_32_3 w_36_2 w_36_3 w_40_2 w_40_3 w_44_2 w_44_3 w_118_0 w_118_1 w_118_2 w_118_3 w_122_0 w_125_0 w_128_0 w_131_0 w_132_0 w_134_0 w_136_0 w_176_0 w_177_0 w_178_0 w_179_0 w_180_0 w_180_1 w_180_2 w_180_3 w_181_0 w_187_0 w_193_0 w_195_0 w_196_0 w_197_0 outputs

def parallel_generatedRoot_100 (backend : MxxRuntime.BackendContext) (hashModel : MxxRuntime.HashModel) (params : Params) (i_0 : Nat) (inputs : (parallel_generatedRoot_100.InputType)) (outputs : (parallel_generatedRoot_100.OutputType)) : Prop :=
  ∃ witness : parallel_generatedRoot_100.Witness,
    parallel_generatedRoot_100.body backend hashModel params i_0 inputs outputs witness

abbrev parallel_generatedRoot_102.constraints_0 (w_0_0 : Fin 2 → Fin 4 → mxxMat1) (w_2_0 : Int) (w_3_0 : Int) (w_4_0 : Fin 4 → mxxMat1) (w_5_0 : Int) (w_6_0 : mxxMat1) (outputs : mxxMat1) : Prop :=
  w_2_0 ≠ 0 ∧
  0 ≤ w_3_0 ∧
  w_3_0 < 2 ∧
  MxxRuntime.familyGetDynamic w_0_0 w_3_0 w_4_0 ∧
  w_2_0 ≠ 0 ∧
  0 ≤ w_5_0 ∧
  w_5_0 < 4 ∧
  MxxRuntime.familyGetDynamic w_4_0 w_5_0 w_6_0 ∧
  outputs = w_6_0

def parallel_generatedRoot_102 (backend : MxxRuntime.BackendContext) (_ : MxxRuntime.HashModel) (params : Params) (i_0 : Nat) (inputs : (Fin 2 → Fin 4 → mxxMat1) × Int × Unit) (outputs : mxxMat1) : Prop :=
  let _params := params
  let _backend := backend
  let w_0_0 : Fin 2 → Fin 4 → mxxMat1 := inputs.1
  let w_2_0 : Int := inputs.2.1
  let w_1_0 : Int := (Int.ofNat i_0)
  let w_3_0 : Int := (w_1_0 / w_2_0)
  ∃ (w_4_0 : Fin 4 → mxxMat1),
    let w_5_0 : Int := (w_1_0 % w_2_0)
    ∃ (w_6_0 : mxxMat1),
      parallel_generatedRoot_102.constraints_0 w_0_0 w_2_0 w_3_0 w_4_0 w_5_0 w_6_0 outputs

abbrev parallel_generatedRoot_104.constraints_0 (w_0_0 : Fin 2 → Fin 4 → mxxMat1) (w_2_0 : Int) (w_3_0 : Int) (w_4_0 : Fin 4 → mxxMat1) (w_5_0 : Int) (w_6_0 : mxxMat1) (outputs : mxxMat1) : Prop :=
  w_2_0 ≠ 0 ∧
  0 ≤ w_3_0 ∧
  w_3_0 < 2 ∧
  MxxRuntime.familyGetDynamic w_0_0 w_3_0 w_4_0 ∧
  w_2_0 ≠ 0 ∧
  0 ≤ w_5_0 ∧
  w_5_0 < 4 ∧
  MxxRuntime.familyGetDynamic w_4_0 w_5_0 w_6_0 ∧
  outputs = w_6_0

def parallel_generatedRoot_104 (backend : MxxRuntime.BackendContext) (_ : MxxRuntime.HashModel) (params : Params) (i_0 : Nat) (inputs : (Fin 2 → Fin 4 → mxxMat1) × Int × Unit) (outputs : mxxMat1) : Prop :=
  let _params := params
  let _backend := backend
  let w_0_0 : Fin 2 → Fin 4 → mxxMat1 := inputs.1
  let w_2_0 : Int := inputs.2.1
  let w_1_0 : Int := (Int.ofNat i_0)
  let w_3_0 : Int := (w_1_0 / w_2_0)
  ∃ (w_4_0 : Fin 4 → mxxMat1),
    let w_5_0 : Int := (w_1_0 % w_2_0)
    ∃ (w_6_0 : mxxMat1),
      parallel_generatedRoot_104.constraints_0 w_0_0 w_2_0 w_3_0 w_4_0 w_5_0 w_6_0 outputs

abbrev parallel_generatedRoot_106.constraints_0 (w_0_0 : Fin 2 → Fin 4 → mxxMat1) (w_2_0 : Int) (w_3_0 : Int) (w_4_0 : Fin 4 → mxxMat1) (w_5_0 : Int) (w_6_0 : mxxMat1) (outputs : mxxMat1) : Prop :=
  w_2_0 ≠ 0 ∧
  0 ≤ w_3_0 ∧
  w_3_0 < 2 ∧
  MxxRuntime.familyGetDynamic w_0_0 w_3_0 w_4_0 ∧
  w_2_0 ≠ 0 ∧
  0 ≤ w_5_0 ∧
  w_5_0 < 4 ∧
  MxxRuntime.familyGetDynamic w_4_0 w_5_0 w_6_0 ∧
  outputs = w_6_0

def parallel_generatedRoot_106 (backend : MxxRuntime.BackendContext) (_ : MxxRuntime.HashModel) (params : Params) (i_0 : Nat) (inputs : (Fin 2 → Fin 4 → mxxMat1) × Int × Unit) (outputs : mxxMat1) : Prop :=
  let _params := params
  let _backend := backend
  let w_0_0 : Fin 2 → Fin 4 → mxxMat1 := inputs.1
  let w_2_0 : Int := inputs.2.1
  let w_1_0 : Int := (Int.ofNat i_0)
  let w_3_0 : Int := (w_1_0 / w_2_0)
  ∃ (w_4_0 : Fin 4 → mxxMat1),
    let w_5_0 : Int := (w_1_0 % w_2_0)
    ∃ (w_6_0 : mxxMat1),
      parallel_generatedRoot_106.constraints_0 w_0_0 w_2_0 w_3_0 w_4_0 w_5_0 w_6_0 outputs

abbrev parallel_generatedRoot_108.constraints_0 (w_0_0 : Fin 2 → Fin 4 → mxxMat1) (w_2_0 : Int) (w_3_0 : Int) (w_4_0 : Fin 4 → mxxMat1) (w_5_0 : Int) (w_6_0 : mxxMat1) (outputs : mxxMat1) : Prop :=
  w_2_0 ≠ 0 ∧
  0 ≤ w_3_0 ∧
  w_3_0 < 2 ∧
  MxxRuntime.familyGetDynamic w_0_0 w_3_0 w_4_0 ∧
  w_2_0 ≠ 0 ∧
  0 ≤ w_5_0 ∧
  w_5_0 < 4 ∧
  MxxRuntime.familyGetDynamic w_4_0 w_5_0 w_6_0 ∧
  outputs = w_6_0

def parallel_generatedRoot_108 (backend : MxxRuntime.BackendContext) (_ : MxxRuntime.HashModel) (params : Params) (i_0 : Nat) (inputs : (Fin 2 → Fin 4 → mxxMat1) × Int × Unit) (outputs : mxxMat1) : Prop :=
  let _params := params
  let _backend := backend
  let w_0_0 : Fin 2 → Fin 4 → mxxMat1 := inputs.1
  let w_2_0 : Int := inputs.2.1
  let w_1_0 : Int := (Int.ofNat i_0)
  let w_3_0 : Int := (w_1_0 / w_2_0)
  ∃ (w_4_0 : Fin 4 → mxxMat1),
    let w_5_0 : Int := (w_1_0 % w_2_0)
    ∃ (w_6_0 : mxxMat1),
      parallel_generatedRoot_108.constraints_0 w_0_0 w_2_0 w_3_0 w_4_0 w_5_0 w_6_0 outputs

abbrev parallel_generatedRoot_110.constraints_0 (w_0_0 : Fin 2 → Fin 8 → mxxMat1) (w_2_0 : Int) (w_3_0 : Int) (w_4_0 : Fin 8 → mxxMat1) (w_5_0 : Int) (w_6_0 : mxxMat1) (outputs : mxxMat1) : Prop :=
  w_2_0 ≠ 0 ∧
  0 ≤ w_3_0 ∧
  w_3_0 < 2 ∧
  MxxRuntime.familyGetDynamic w_0_0 w_3_0 w_4_0 ∧
  w_2_0 ≠ 0 ∧
  0 ≤ w_5_0 ∧
  w_5_0 < 8 ∧
  MxxRuntime.familyGetDynamic w_4_0 w_5_0 w_6_0 ∧
  outputs = w_6_0

def parallel_generatedRoot_110 (backend : MxxRuntime.BackendContext) (_ : MxxRuntime.HashModel) (params : Params) (i_0 : Nat) (inputs : (Fin 2 → Fin 8 → mxxMat1) × Int × Unit) (outputs : mxxMat1) : Prop :=
  let _params := params
  let _backend := backend
  let w_0_0 : Fin 2 → Fin 8 → mxxMat1 := inputs.1
  let w_2_0 : Int := inputs.2.1
  let w_1_0 : Int := (Int.ofNat i_0)
  let w_3_0 : Int := (w_1_0 / w_2_0)
  ∃ (w_4_0 : Fin 8 → mxxMat1),
    let w_5_0 : Int := (w_1_0 % w_2_0)
    ∃ (w_6_0 : mxxMat1),
      parallel_generatedRoot_110.constraints_0 w_0_0 w_2_0 w_3_0 w_4_0 w_5_0 w_6_0 outputs

abbrev parallel_generatedRoot_112.constraints_0 (w_0_0 : Fin 2 → Fin 8 → mxxMat1) (w_2_0 : Int) (w_3_0 : Int) (w_4_0 : Fin 8 → mxxMat1) (w_5_0 : Int) (w_6_0 : mxxMat1) (outputs : mxxMat1) : Prop :=
  w_2_0 ≠ 0 ∧
  0 ≤ w_3_0 ∧
  w_3_0 < 2 ∧
  MxxRuntime.familyGetDynamic w_0_0 w_3_0 w_4_0 ∧
  w_2_0 ≠ 0 ∧
  0 ≤ w_5_0 ∧
  w_5_0 < 8 ∧
  MxxRuntime.familyGetDynamic w_4_0 w_5_0 w_6_0 ∧
  outputs = w_6_0

def parallel_generatedRoot_112 (backend : MxxRuntime.BackendContext) (_ : MxxRuntime.HashModel) (params : Params) (i_0 : Nat) (inputs : (Fin 2 → Fin 8 → mxxMat1) × Int × Unit) (outputs : mxxMat1) : Prop :=
  let _params := params
  let _backend := backend
  let w_0_0 : Fin 2 → Fin 8 → mxxMat1 := inputs.1
  let w_2_0 : Int := inputs.2.1
  let w_1_0 : Int := (Int.ofNat i_0)
  let w_3_0 : Int := (w_1_0 / w_2_0)
  ∃ (w_4_0 : Fin 8 → mxxMat1),
    let w_5_0 : Int := (w_1_0 % w_2_0)
    ∃ (w_6_0 : mxxMat1),
      parallel_generatedRoot_112.constraints_0 w_0_0 w_2_0 w_3_0 w_4_0 w_5_0 w_6_0 outputs

abbrev parallel_generatedRoot_114.constraints_0 (w_0_0 : Fin 2 → Fin 8 → mxxMat1) (w_2_0 : Int) (w_3_0 : Int) (w_4_0 : Fin 8 → mxxMat1) (w_5_0 : Int) (w_6_0 : mxxMat1) (outputs : mxxMat1) : Prop :=
  w_2_0 ≠ 0 ∧
  0 ≤ w_3_0 ∧
  w_3_0 < 2 ∧
  MxxRuntime.familyGetDynamic w_0_0 w_3_0 w_4_0 ∧
  w_2_0 ≠ 0 ∧
  0 ≤ w_5_0 ∧
  w_5_0 < 8 ∧
  MxxRuntime.familyGetDynamic w_4_0 w_5_0 w_6_0 ∧
  outputs = w_6_0

def parallel_generatedRoot_114 (backend : MxxRuntime.BackendContext) (_ : MxxRuntime.HashModel) (params : Params) (i_0 : Nat) (inputs : (Fin 2 → Fin 8 → mxxMat1) × Int × Unit) (outputs : mxxMat1) : Prop :=
  let _params := params
  let _backend := backend
  let w_0_0 : Fin 2 → Fin 8 → mxxMat1 := inputs.1
  let w_2_0 : Int := inputs.2.1
  let w_1_0 : Int := (Int.ofNat i_0)
  let w_3_0 : Int := (w_1_0 / w_2_0)
  ∃ (w_4_0 : Fin 8 → mxxMat1),
    let w_5_0 : Int := (w_1_0 % w_2_0)
    ∃ (w_6_0 : mxxMat1),
      parallel_generatedRoot_114.constraints_0 w_0_0 w_2_0 w_3_0 w_4_0 w_5_0 w_6_0 outputs

abbrev parallel_generatedRoot_116.constraints_0 (w_0_0 : Fin 2 → Fin 8 → mxxMat1) (w_2_0 : Int) (w_3_0 : Int) (w_4_0 : Fin 8 → mxxMat1) (w_5_0 : Int) (w_6_0 : mxxMat1) (outputs : mxxMat1) : Prop :=
  w_2_0 ≠ 0 ∧
  0 ≤ w_3_0 ∧
  w_3_0 < 2 ∧
  MxxRuntime.familyGetDynamic w_0_0 w_3_0 w_4_0 ∧
  w_2_0 ≠ 0 ∧
  0 ≤ w_5_0 ∧
  w_5_0 < 8 ∧
  MxxRuntime.familyGetDynamic w_4_0 w_5_0 w_6_0 ∧
  outputs = w_6_0

def parallel_generatedRoot_116 (backend : MxxRuntime.BackendContext) (_ : MxxRuntime.HashModel) (params : Params) (i_0 : Nat) (inputs : (Fin 2 → Fin 8 → mxxMat1) × Int × Unit) (outputs : mxxMat1) : Prop :=
  let _params := params
  let _backend := backend
  let w_0_0 : Fin 2 → Fin 8 → mxxMat1 := inputs.1
  let w_2_0 : Int := inputs.2.1
  let w_1_0 : Int := (Int.ofNat i_0)
  let w_3_0 : Int := (w_1_0 / w_2_0)
  ∃ (w_4_0 : Fin 8 → mxxMat1),
    let w_5_0 : Int := (w_1_0 % w_2_0)
    ∃ (w_6_0 : mxxMat1),
      parallel_generatedRoot_116.constraints_0 w_0_0 w_2_0 w_3_0 w_4_0 w_5_0 w_6_0 outputs

abbrev parallel_generatedRoot_118.constraints_0 (w_0_0 : Fin 2 → Fin 8 → mxxMat1) (w_2_0 : Int) (w_3_0 : Int) (w_4_0 : Fin 8 → mxxMat1) (w_5_0 : Int) (w_6_0 : mxxMat1) (outputs : mxxMat1) : Prop :=
  w_2_0 ≠ 0 ∧
  0 ≤ w_3_0 ∧
  w_3_0 < 2 ∧
  MxxRuntime.familyGetDynamic w_0_0 w_3_0 w_4_0 ∧
  w_2_0 ≠ 0 ∧
  0 ≤ w_5_0 ∧
  w_5_0 < 8 ∧
  MxxRuntime.familyGetDynamic w_4_0 w_5_0 w_6_0 ∧
  outputs = w_6_0

def parallel_generatedRoot_118 (backend : MxxRuntime.BackendContext) (_ : MxxRuntime.HashModel) (params : Params) (i_0 : Nat) (inputs : (Fin 2 → Fin 8 → mxxMat1) × Int × Unit) (outputs : mxxMat1) : Prop :=
  let _params := params
  let _backend := backend
  let w_0_0 : Fin 2 → Fin 8 → mxxMat1 := inputs.1
  let w_2_0 : Int := inputs.2.1
  let w_1_0 : Int := (Int.ofNat i_0)
  let w_3_0 : Int := (w_1_0 / w_2_0)
  ∃ (w_4_0 : Fin 8 → mxxMat1),
    let w_5_0 : Int := (w_1_0 % w_2_0)
    ∃ (w_6_0 : mxxMat1),
      parallel_generatedRoot_118.constraints_0 w_0_0 w_2_0 w_3_0 w_4_0 w_5_0 w_6_0 outputs

abbrev parallel_generatedRoot_120.constraints_0 (w_0_0 : Fin 2 → Fin 8 → mxxMat1) (w_2_0 : Int) (w_3_0 : Int) (w_4_0 : Fin 8 → mxxMat1) (w_5_0 : Int) (w_6_0 : mxxMat1) (outputs : mxxMat1) : Prop :=
  w_2_0 ≠ 0 ∧
  0 ≤ w_3_0 ∧
  w_3_0 < 2 ∧
  MxxRuntime.familyGetDynamic w_0_0 w_3_0 w_4_0 ∧
  w_2_0 ≠ 0 ∧
  0 ≤ w_5_0 ∧
  w_5_0 < 8 ∧
  MxxRuntime.familyGetDynamic w_4_0 w_5_0 w_6_0 ∧
  outputs = w_6_0

def parallel_generatedRoot_120 (backend : MxxRuntime.BackendContext) (_ : MxxRuntime.HashModel) (params : Params) (i_0 : Nat) (inputs : (Fin 2 → Fin 8 → mxxMat1) × Int × Unit) (outputs : mxxMat1) : Prop :=
  let _params := params
  let _backend := backend
  let w_0_0 : Fin 2 → Fin 8 → mxxMat1 := inputs.1
  let w_2_0 : Int := inputs.2.1
  let w_1_0 : Int := (Int.ofNat i_0)
  let w_3_0 : Int := (w_1_0 / w_2_0)
  ∃ (w_4_0 : Fin 8 → mxxMat1),
    let w_5_0 : Int := (w_1_0 % w_2_0)
    ∃ (w_6_0 : mxxMat1),
      parallel_generatedRoot_120.constraints_0 w_0_0 w_2_0 w_3_0 w_4_0 w_5_0 w_6_0 outputs

abbrev parallel_generatedRoot_122.constraints_0 (w_0_0 : Fin 2 → Fin 8 → mxxMat1) (w_2_0 : Int) (w_3_0 : Int) (w_4_0 : Fin 8 → mxxMat1) (w_5_0 : Int) (w_6_0 : mxxMat1) (outputs : mxxMat1) : Prop :=
  w_2_0 ≠ 0 ∧
  0 ≤ w_3_0 ∧
  w_3_0 < 2 ∧
  MxxRuntime.familyGetDynamic w_0_0 w_3_0 w_4_0 ∧
  w_2_0 ≠ 0 ∧
  0 ≤ w_5_0 ∧
  w_5_0 < 8 ∧
  MxxRuntime.familyGetDynamic w_4_0 w_5_0 w_6_0 ∧
  outputs = w_6_0

def parallel_generatedRoot_122 (backend : MxxRuntime.BackendContext) (_ : MxxRuntime.HashModel) (params : Params) (i_0 : Nat) (inputs : (Fin 2 → Fin 8 → mxxMat1) × Int × Unit) (outputs : mxxMat1) : Prop :=
  let _params := params
  let _backend := backend
  let w_0_0 : Fin 2 → Fin 8 → mxxMat1 := inputs.1
  let w_2_0 : Int := inputs.2.1
  let w_1_0 : Int := (Int.ofNat i_0)
  let w_3_0 : Int := (w_1_0 / w_2_0)
  ∃ (w_4_0 : Fin 8 → mxxMat1),
    let w_5_0 : Int := (w_1_0 % w_2_0)
    ∃ (w_6_0 : mxxMat1),
      parallel_generatedRoot_122.constraints_0 w_0_0 w_2_0 w_3_0 w_4_0 w_5_0 w_6_0 outputs

abbrev parallel_generatedRoot_124.constraints_0 (w_0_0 : Fin 2 → Fin 8 → mxxMat1) (w_2_0 : Int) (w_3_0 : Int) (w_4_0 : Fin 8 → mxxMat1) (w_5_0 : Int) (w_6_0 : mxxMat1) (outputs : mxxMat1) : Prop :=
  w_2_0 ≠ 0 ∧
  0 ≤ w_3_0 ∧
  w_3_0 < 2 ∧
  MxxRuntime.familyGetDynamic w_0_0 w_3_0 w_4_0 ∧
  w_2_0 ≠ 0 ∧
  0 ≤ w_5_0 ∧
  w_5_0 < 8 ∧
  MxxRuntime.familyGetDynamic w_4_0 w_5_0 w_6_0 ∧
  outputs = w_6_0

def parallel_generatedRoot_124 (backend : MxxRuntime.BackendContext) (_ : MxxRuntime.HashModel) (params : Params) (i_0 : Nat) (inputs : (Fin 2 → Fin 8 → mxxMat1) × Int × Unit) (outputs : mxxMat1) : Prop :=
  let _params := params
  let _backend := backend
  let w_0_0 : Fin 2 → Fin 8 → mxxMat1 := inputs.1
  let w_2_0 : Int := inputs.2.1
  let w_1_0 : Int := (Int.ofNat i_0)
  let w_3_0 : Int := (w_1_0 / w_2_0)
  ∃ (w_4_0 : Fin 8 → mxxMat1),
    let w_5_0 : Int := (w_1_0 % w_2_0)
    ∃ (w_6_0 : mxxMat1),
      parallel_generatedRoot_124.constraints_0 w_0_0 w_2_0 w_3_0 w_4_0 w_5_0 w_6_0 outputs

abbrev parallel_generatedRoot_126.constraints_0 (w_0_0 : Fin 2 → Fin 8 → mxxMat1) (w_2_0 : Int) (w_3_0 : Int) (w_4_0 : Fin 8 → mxxMat1) (w_5_0 : Int) (w_6_0 : mxxMat1) (outputs : mxxMat1) : Prop :=
  w_2_0 ≠ 0 ∧
  0 ≤ w_3_0 ∧
  w_3_0 < 2 ∧
  MxxRuntime.familyGetDynamic w_0_0 w_3_0 w_4_0 ∧
  w_2_0 ≠ 0 ∧
  0 ≤ w_5_0 ∧
  w_5_0 < 8 ∧
  MxxRuntime.familyGetDynamic w_4_0 w_5_0 w_6_0 ∧
  outputs = w_6_0

def parallel_generatedRoot_126 (backend : MxxRuntime.BackendContext) (_ : MxxRuntime.HashModel) (params : Params) (i_0 : Nat) (inputs : (Fin 2 → Fin 8 → mxxMat1) × Int × Unit) (outputs : mxxMat1) : Prop :=
  let _params := params
  let _backend := backend
  let w_0_0 : Fin 2 → Fin 8 → mxxMat1 := inputs.1
  let w_2_0 : Int := inputs.2.1
  let w_1_0 : Int := (Int.ofNat i_0)
  let w_3_0 : Int := (w_1_0 / w_2_0)
  ∃ (w_4_0 : Fin 8 → mxxMat1),
    let w_5_0 : Int := (w_1_0 % w_2_0)
    ∃ (w_6_0 : mxxMat1),
      parallel_generatedRoot_126.constraints_0 w_0_0 w_2_0 w_3_0 w_4_0 w_5_0 w_6_0 outputs

abbrev parallel_generatedRoot_128.constraints_0 (w_0_0 : Fin 2 → Fin 8 → mxxMat1) (w_2_0 : Int) (w_3_0 : Int) (w_4_0 : Fin 8 → mxxMat1) (w_5_0 : Int) (w_6_0 : mxxMat1) (outputs : mxxMat1) : Prop :=
  w_2_0 ≠ 0 ∧
  0 ≤ w_3_0 ∧
  w_3_0 < 2 ∧
  MxxRuntime.familyGetDynamic w_0_0 w_3_0 w_4_0 ∧
  w_2_0 ≠ 0 ∧
  0 ≤ w_5_0 ∧
  w_5_0 < 8 ∧
  MxxRuntime.familyGetDynamic w_4_0 w_5_0 w_6_0 ∧
  outputs = w_6_0

def parallel_generatedRoot_128 (backend : MxxRuntime.BackendContext) (_ : MxxRuntime.HashModel) (params : Params) (i_0 : Nat) (inputs : (Fin 2 → Fin 8 → mxxMat1) × Int × Unit) (outputs : mxxMat1) : Prop :=
  let _params := params
  let _backend := backend
  let w_0_0 : Fin 2 → Fin 8 → mxxMat1 := inputs.1
  let w_2_0 : Int := inputs.2.1
  let w_1_0 : Int := (Int.ofNat i_0)
  let w_3_0 : Int := (w_1_0 / w_2_0)
  ∃ (w_4_0 : Fin 8 → mxxMat1),
    let w_5_0 : Int := (w_1_0 % w_2_0)
    ∃ (w_6_0 : mxxMat1),
      parallel_generatedRoot_128.constraints_0 w_0_0 w_2_0 w_3_0 w_4_0 w_5_0 w_6_0 outputs

abbrev parallel_generatedRoot_130.constraints_0 (w_0_0 : Fin 2 → Fin 8 → mxxMat1) (w_2_0 : Int) (w_3_0 : Int) (w_4_0 : Fin 8 → mxxMat1) (w_5_0 : Int) (w_6_0 : mxxMat1) (outputs : mxxMat1) : Prop :=
  w_2_0 ≠ 0 ∧
  0 ≤ w_3_0 ∧
  w_3_0 < 2 ∧
  MxxRuntime.familyGetDynamic w_0_0 w_3_0 w_4_0 ∧
  w_2_0 ≠ 0 ∧
  0 ≤ w_5_0 ∧
  w_5_0 < 8 ∧
  MxxRuntime.familyGetDynamic w_4_0 w_5_0 w_6_0 ∧
  outputs = w_6_0

def parallel_generatedRoot_130 (backend : MxxRuntime.BackendContext) (_ : MxxRuntime.HashModel) (params : Params) (i_0 : Nat) (inputs : (Fin 2 → Fin 8 → mxxMat1) × Int × Unit) (outputs : mxxMat1) : Prop :=
  let _params := params
  let _backend := backend
  let w_0_0 : Fin 2 → Fin 8 → mxxMat1 := inputs.1
  let w_2_0 : Int := inputs.2.1
  let w_1_0 : Int := (Int.ofNat i_0)
  let w_3_0 : Int := (w_1_0 / w_2_0)
  ∃ (w_4_0 : Fin 8 → mxxMat1),
    let w_5_0 : Int := (w_1_0 % w_2_0)
    ∃ (w_6_0 : mxxMat1),
      parallel_generatedRoot_130.constraints_0 w_0_0 w_2_0 w_3_0 w_4_0 w_5_0 w_6_0 outputs

abbrev parallel_generatedRoot_132.constraints_0 (w_0_0 : Fin 2 → Fin 8 → mxxMat1) (w_2_0 : Int) (w_3_0 : Int) (w_4_0 : Fin 8 → mxxMat1) (w_5_0 : Int) (w_6_0 : mxxMat1) (outputs : mxxMat1) : Prop :=
  w_2_0 ≠ 0 ∧
  0 ≤ w_3_0 ∧
  w_3_0 < 2 ∧
  MxxRuntime.familyGetDynamic w_0_0 w_3_0 w_4_0 ∧
  w_2_0 ≠ 0 ∧
  0 ≤ w_5_0 ∧
  w_5_0 < 8 ∧
  MxxRuntime.familyGetDynamic w_4_0 w_5_0 w_6_0 ∧
  outputs = w_6_0

def parallel_generatedRoot_132 (backend : MxxRuntime.BackendContext) (_ : MxxRuntime.HashModel) (params : Params) (i_0 : Nat) (inputs : (Fin 2 → Fin 8 → mxxMat1) × Int × Unit) (outputs : mxxMat1) : Prop :=
  let _params := params
  let _backend := backend
  let w_0_0 : Fin 2 → Fin 8 → mxxMat1 := inputs.1
  let w_2_0 : Int := inputs.2.1
  let w_1_0 : Int := (Int.ofNat i_0)
  let w_3_0 : Int := (w_1_0 / w_2_0)
  ∃ (w_4_0 : Fin 8 → mxxMat1),
    let w_5_0 : Int := (w_1_0 % w_2_0)
    ∃ (w_6_0 : mxxMat1),
      parallel_generatedRoot_132.constraints_0 w_0_0 w_2_0 w_3_0 w_4_0 w_5_0 w_6_0 outputs

abbrev parallel_generatedRoot_134.constraints_0 (w_0_0 : Fin 2 → Fin 8 → mxxMat1) (w_2_0 : Int) (w_3_0 : Int) (w_4_0 : Fin 8 → mxxMat1) (w_5_0 : Int) (w_6_0 : mxxMat1) (outputs : mxxMat1) : Prop :=
  w_2_0 ≠ 0 ∧
  0 ≤ w_3_0 ∧
  w_3_0 < 2 ∧
  MxxRuntime.familyGetDynamic w_0_0 w_3_0 w_4_0 ∧
  w_2_0 ≠ 0 ∧
  0 ≤ w_5_0 ∧
  w_5_0 < 8 ∧
  MxxRuntime.familyGetDynamic w_4_0 w_5_0 w_6_0 ∧
  outputs = w_6_0

def parallel_generatedRoot_134 (backend : MxxRuntime.BackendContext) (_ : MxxRuntime.HashModel) (params : Params) (i_0 : Nat) (inputs : (Fin 2 → Fin 8 → mxxMat1) × Int × Unit) (outputs : mxxMat1) : Prop :=
  let _params := params
  let _backend := backend
  let w_0_0 : Fin 2 → Fin 8 → mxxMat1 := inputs.1
  let w_2_0 : Int := inputs.2.1
  let w_1_0 : Int := (Int.ofNat i_0)
  let w_3_0 : Int := (w_1_0 / w_2_0)
  ∃ (w_4_0 : Fin 8 → mxxMat1),
    let w_5_0 : Int := (w_1_0 % w_2_0)
    ∃ (w_6_0 : mxxMat1),
      parallel_generatedRoot_134.constraints_0 w_0_0 w_2_0 w_3_0 w_4_0 w_5_0 w_6_0 outputs

abbrev parallel_generatedRoot_136.constraints_0 (w_0_0 : Fin 2 → Fin 8 → mxxMat1) (w_2_0 : Int) (w_3_0 : Int) (w_4_0 : Fin 8 → mxxMat1) (w_5_0 : Int) (w_6_0 : mxxMat1) (outputs : mxxMat1) : Prop :=
  w_2_0 ≠ 0 ∧
  0 ≤ w_3_0 ∧
  w_3_0 < 2 ∧
  MxxRuntime.familyGetDynamic w_0_0 w_3_0 w_4_0 ∧
  w_2_0 ≠ 0 ∧
  0 ≤ w_5_0 ∧
  w_5_0 < 8 ∧
  MxxRuntime.familyGetDynamic w_4_0 w_5_0 w_6_0 ∧
  outputs = w_6_0

def parallel_generatedRoot_136 (backend : MxxRuntime.BackendContext) (_ : MxxRuntime.HashModel) (params : Params) (i_0 : Nat) (inputs : (Fin 2 → Fin 8 → mxxMat1) × Int × Unit) (outputs : mxxMat1) : Prop :=
  let _params := params
  let _backend := backend
  let w_0_0 : Fin 2 → Fin 8 → mxxMat1 := inputs.1
  let w_2_0 : Int := inputs.2.1
  let w_1_0 : Int := (Int.ofNat i_0)
  let w_3_0 : Int := (w_1_0 / w_2_0)
  ∃ (w_4_0 : Fin 8 → mxxMat1),
    let w_5_0 : Int := (w_1_0 % w_2_0)
    ∃ (w_6_0 : mxxMat1),
      parallel_generatedRoot_136.constraints_0 w_0_0 w_2_0 w_3_0 w_4_0 w_5_0 w_6_0 outputs

abbrev parallel_generatedRoot_138.constraints_0 (w_0_0 : Fin 2 → Fin 8 → mxxMat1) (w_2_0 : Int) (w_3_0 : Int) (w_4_0 : Fin 8 → mxxMat1) (w_5_0 : Int) (w_6_0 : mxxMat1) (outputs : mxxMat1) : Prop :=
  w_2_0 ≠ 0 ∧
  0 ≤ w_3_0 ∧
  w_3_0 < 2 ∧
  MxxRuntime.familyGetDynamic w_0_0 w_3_0 w_4_0 ∧
  w_2_0 ≠ 0 ∧
  0 ≤ w_5_0 ∧
  w_5_0 < 8 ∧
  MxxRuntime.familyGetDynamic w_4_0 w_5_0 w_6_0 ∧
  outputs = w_6_0

def parallel_generatedRoot_138 (backend : MxxRuntime.BackendContext) (_ : MxxRuntime.HashModel) (params : Params) (i_0 : Nat) (inputs : (Fin 2 → Fin 8 → mxxMat1) × Int × Unit) (outputs : mxxMat1) : Prop :=
  let _params := params
  let _backend := backend
  let w_0_0 : Fin 2 → Fin 8 → mxxMat1 := inputs.1
  let w_2_0 : Int := inputs.2.1
  let w_1_0 : Int := (Int.ofNat i_0)
  let w_3_0 : Int := (w_1_0 / w_2_0)
  ∃ (w_4_0 : Fin 8 → mxxMat1),
    let w_5_0 : Int := (w_1_0 % w_2_0)
    ∃ (w_6_0 : mxxMat1),
      parallel_generatedRoot_138.constraints_0 w_0_0 w_2_0 w_3_0 w_4_0 w_5_0 w_6_0 outputs

abbrev parallel_generatedRoot_140.constraints_0 (w_0_0 : Fin 2 → Fin 8 → mxxMat1) (w_2_0 : Int) (w_3_0 : Int) (w_4_0 : Fin 8 → mxxMat1) (w_5_0 : Int) (w_6_0 : mxxMat1) (outputs : mxxMat1) : Prop :=
  w_2_0 ≠ 0 ∧
  0 ≤ w_3_0 ∧
  w_3_0 < 2 ∧
  MxxRuntime.familyGetDynamic w_0_0 w_3_0 w_4_0 ∧
  w_2_0 ≠ 0 ∧
  0 ≤ w_5_0 ∧
  w_5_0 < 8 ∧
  MxxRuntime.familyGetDynamic w_4_0 w_5_0 w_6_0 ∧
  outputs = w_6_0

def parallel_generatedRoot_140 (backend : MxxRuntime.BackendContext) (_ : MxxRuntime.HashModel) (params : Params) (i_0 : Nat) (inputs : (Fin 2 → Fin 8 → mxxMat1) × Int × Unit) (outputs : mxxMat1) : Prop :=
  let _params := params
  let _backend := backend
  let w_0_0 : Fin 2 → Fin 8 → mxxMat1 := inputs.1
  let w_2_0 : Int := inputs.2.1
  let w_1_0 : Int := (Int.ofNat i_0)
  let w_3_0 : Int := (w_1_0 / w_2_0)
  ∃ (w_4_0 : Fin 8 → mxxMat1),
    let w_5_0 : Int := (w_1_0 % w_2_0)
    ∃ (w_6_0 : mxxMat1),
      parallel_generatedRoot_140.constraints_0 w_0_0 w_2_0 w_3_0 w_4_0 w_5_0 w_6_0 outputs

abbrev parallel_generatedRoot_142.constraints_0 (w_0_0 : Fin 2 → Fin 7 → mxxMat1) (w_2_0 : Int) (w_3_0 : Int) (w_4_0 : Fin 7 → mxxMat1) (w_5_0 : Int) (w_6_0 : mxxMat1) (outputs : mxxMat1) : Prop :=
  w_2_0 ≠ 0 ∧
  0 ≤ w_3_0 ∧
  w_3_0 < 2 ∧
  MxxRuntime.familyGetDynamic w_0_0 w_3_0 w_4_0 ∧
  w_2_0 ≠ 0 ∧
  0 ≤ w_5_0 ∧
  w_5_0 < 7 ∧
  MxxRuntime.familyGetDynamic w_4_0 w_5_0 w_6_0 ∧
  outputs = w_6_0

def parallel_generatedRoot_142 (backend : MxxRuntime.BackendContext) (_ : MxxRuntime.HashModel) (params : Params) (i_0 : Nat) (inputs : (Fin 2 → Fin 7 → mxxMat1) × Int × Unit) (outputs : mxxMat1) : Prop :=
  let _params := params
  let _backend := backend
  let w_0_0 : Fin 2 → Fin 7 → mxxMat1 := inputs.1
  let w_2_0 : Int := inputs.2.1
  let w_1_0 : Int := (Int.ofNat i_0)
  let w_3_0 : Int := (w_1_0 / w_2_0)
  ∃ (w_4_0 : Fin 7 → mxxMat1),
    let w_5_0 : Int := (w_1_0 % w_2_0)
    ∃ (w_6_0 : mxxMat1),
      parallel_generatedRoot_142.constraints_0 w_0_0 w_2_0 w_3_0 w_4_0 w_5_0 w_6_0 outputs

abbrev parallel_generatedRoot_144.constraints_0 (w_0_0 : Fin 2 → Fin 7 → mxxMat1) (w_2_0 : Int) (w_3_0 : Int) (w_4_0 : Fin 7 → mxxMat1) (w_5_0 : Int) (w_6_0 : mxxMat1) (outputs : mxxMat1) : Prop :=
  w_2_0 ≠ 0 ∧
  0 ≤ w_3_0 ∧
  w_3_0 < 2 ∧
  MxxRuntime.familyGetDynamic w_0_0 w_3_0 w_4_0 ∧
  w_2_0 ≠ 0 ∧
  0 ≤ w_5_0 ∧
  w_5_0 < 7 ∧
  MxxRuntime.familyGetDynamic w_4_0 w_5_0 w_6_0 ∧
  outputs = w_6_0

def parallel_generatedRoot_144 (backend : MxxRuntime.BackendContext) (_ : MxxRuntime.HashModel) (params : Params) (i_0 : Nat) (inputs : (Fin 2 → Fin 7 → mxxMat1) × Int × Unit) (outputs : mxxMat1) : Prop :=
  let _params := params
  let _backend := backend
  let w_0_0 : Fin 2 → Fin 7 → mxxMat1 := inputs.1
  let w_2_0 : Int := inputs.2.1
  let w_1_0 : Int := (Int.ofNat i_0)
  let w_3_0 : Int := (w_1_0 / w_2_0)
  ∃ (w_4_0 : Fin 7 → mxxMat1),
    let w_5_0 : Int := (w_1_0 % w_2_0)
    ∃ (w_6_0 : mxxMat1),
      parallel_generatedRoot_144.constraints_0 w_0_0 w_2_0 w_3_0 w_4_0 w_5_0 w_6_0 outputs

abbrev parallel_generatedRoot_146.constraints_0 (w_0_0 : Fin 2 → Fin 7 → mxxMat1) (w_2_0 : Int) (w_3_0 : Int) (w_4_0 : Fin 7 → mxxMat1) (w_5_0 : Int) (w_6_0 : mxxMat1) (outputs : mxxMat1) : Prop :=
  w_2_0 ≠ 0 ∧
  0 ≤ w_3_0 ∧
  w_3_0 < 2 ∧
  MxxRuntime.familyGetDynamic w_0_0 w_3_0 w_4_0 ∧
  w_2_0 ≠ 0 ∧
  0 ≤ w_5_0 ∧
  w_5_0 < 7 ∧
  MxxRuntime.familyGetDynamic w_4_0 w_5_0 w_6_0 ∧
  outputs = w_6_0

def parallel_generatedRoot_146 (backend : MxxRuntime.BackendContext) (_ : MxxRuntime.HashModel) (params : Params) (i_0 : Nat) (inputs : (Fin 2 → Fin 7 → mxxMat1) × Int × Unit) (outputs : mxxMat1) : Prop :=
  let _params := params
  let _backend := backend
  let w_0_0 : Fin 2 → Fin 7 → mxxMat1 := inputs.1
  let w_2_0 : Int := inputs.2.1
  let w_1_0 : Int := (Int.ofNat i_0)
  let w_3_0 : Int := (w_1_0 / w_2_0)
  ∃ (w_4_0 : Fin 7 → mxxMat1),
    let w_5_0 : Int := (w_1_0 % w_2_0)
    ∃ (w_6_0 : mxxMat1),
      parallel_generatedRoot_146.constraints_0 w_0_0 w_2_0 w_3_0 w_4_0 w_5_0 w_6_0 outputs

abbrev parallel_generatedRoot_148.constraints_0 (w_0_0 : Fin 2 → Fin 7 → mxxMat1) (w_2_0 : Int) (w_3_0 : Int) (w_4_0 : Fin 7 → mxxMat1) (w_5_0 : Int) (w_6_0 : mxxMat1) (outputs : mxxMat1) : Prop :=
  w_2_0 ≠ 0 ∧
  0 ≤ w_3_0 ∧
  w_3_0 < 2 ∧
  MxxRuntime.familyGetDynamic w_0_0 w_3_0 w_4_0 ∧
  w_2_0 ≠ 0 ∧
  0 ≤ w_5_0 ∧
  w_5_0 < 7 ∧
  MxxRuntime.familyGetDynamic w_4_0 w_5_0 w_6_0 ∧
  outputs = w_6_0

def parallel_generatedRoot_148 (backend : MxxRuntime.BackendContext) (_ : MxxRuntime.HashModel) (params : Params) (i_0 : Nat) (inputs : (Fin 2 → Fin 7 → mxxMat1) × Int × Unit) (outputs : mxxMat1) : Prop :=
  let _params := params
  let _backend := backend
  let w_0_0 : Fin 2 → Fin 7 → mxxMat1 := inputs.1
  let w_2_0 : Int := inputs.2.1
  let w_1_0 : Int := (Int.ofNat i_0)
  let w_3_0 : Int := (w_1_0 / w_2_0)
  ∃ (w_4_0 : Fin 7 → mxxMat1),
    let w_5_0 : Int := (w_1_0 % w_2_0)
    ∃ (w_6_0 : mxxMat1),
      parallel_generatedRoot_148.constraints_0 w_0_0 w_2_0 w_3_0 w_4_0 w_5_0 w_6_0 outputs

abbrev parallel_generatedRoot_150.constraints_0 (w_0_0 : Fin 2 → Fin 8 → mxxMat1) (w_2_0 : Int) (w_3_0 : Int) (w_4_0 : Fin 8 → mxxMat1) (w_5_0 : Int) (w_6_0 : mxxMat1) (outputs : mxxMat1) : Prop :=
  w_2_0 ≠ 0 ∧
  0 ≤ w_3_0 ∧
  w_3_0 < 2 ∧
  MxxRuntime.familyGetDynamic w_0_0 w_3_0 w_4_0 ∧
  w_2_0 ≠ 0 ∧
  0 ≤ w_5_0 ∧
  w_5_0 < 8 ∧
  MxxRuntime.familyGetDynamic w_4_0 w_5_0 w_6_0 ∧
  outputs = w_6_0

def parallel_generatedRoot_150 (backend : MxxRuntime.BackendContext) (_ : MxxRuntime.HashModel) (params : Params) (i_0 : Nat) (inputs : (Fin 2 → Fin 8 → mxxMat1) × Int × Unit) (outputs : mxxMat1) : Prop :=
  let _params := params
  let _backend := backend
  let w_0_0 : Fin 2 → Fin 8 → mxxMat1 := inputs.1
  let w_2_0 : Int := inputs.2.1
  let w_1_0 : Int := (Int.ofNat i_0)
  let w_3_0 : Int := (w_1_0 / w_2_0)
  ∃ (w_4_0 : Fin 8 → mxxMat1),
    let w_5_0 : Int := (w_1_0 % w_2_0)
    ∃ (w_6_0 : mxxMat1),
      parallel_generatedRoot_150.constraints_0 w_0_0 w_2_0 w_3_0 w_4_0 w_5_0 w_6_0 outputs

abbrev parallel_generatedRoot_152.constraints_0 (w_0_0 : Fin 2 → Fin 8 → mxxMat1) (w_2_0 : Int) (w_3_0 : Int) (w_4_0 : Fin 8 → mxxMat1) (w_5_0 : Int) (w_6_0 : mxxMat1) (outputs : mxxMat1) : Prop :=
  w_2_0 ≠ 0 ∧
  0 ≤ w_3_0 ∧
  w_3_0 < 2 ∧
  MxxRuntime.familyGetDynamic w_0_0 w_3_0 w_4_0 ∧
  w_2_0 ≠ 0 ∧
  0 ≤ w_5_0 ∧
  w_5_0 < 8 ∧
  MxxRuntime.familyGetDynamic w_4_0 w_5_0 w_6_0 ∧
  outputs = w_6_0

def parallel_generatedRoot_152 (backend : MxxRuntime.BackendContext) (_ : MxxRuntime.HashModel) (params : Params) (i_0 : Nat) (inputs : (Fin 2 → Fin 8 → mxxMat1) × Int × Unit) (outputs : mxxMat1) : Prop :=
  let _params := params
  let _backend := backend
  let w_0_0 : Fin 2 → Fin 8 → mxxMat1 := inputs.1
  let w_2_0 : Int := inputs.2.1
  let w_1_0 : Int := (Int.ofNat i_0)
  let w_3_0 : Int := (w_1_0 / w_2_0)
  ∃ (w_4_0 : Fin 8 → mxxMat1),
    let w_5_0 : Int := (w_1_0 % w_2_0)
    ∃ (w_6_0 : mxxMat1),
      parallel_generatedRoot_152.constraints_0 w_0_0 w_2_0 w_3_0 w_4_0 w_5_0 w_6_0 outputs

abbrev parallel_generatedRoot_154.constraints_0 (w_0_0 : Fin 2 → Fin 8 → mxxMat1) (w_2_0 : Int) (w_3_0 : Int) (w_4_0 : Fin 8 → mxxMat1) (w_5_0 : Int) (w_6_0 : mxxMat1) (outputs : mxxMat1) : Prop :=
  w_2_0 ≠ 0 ∧
  0 ≤ w_3_0 ∧
  w_3_0 < 2 ∧
  MxxRuntime.familyGetDynamic w_0_0 w_3_0 w_4_0 ∧
  w_2_0 ≠ 0 ∧
  0 ≤ w_5_0 ∧
  w_5_0 < 8 ∧
  MxxRuntime.familyGetDynamic w_4_0 w_5_0 w_6_0 ∧
  outputs = w_6_0

def parallel_generatedRoot_154 (backend : MxxRuntime.BackendContext) (_ : MxxRuntime.HashModel) (params : Params) (i_0 : Nat) (inputs : (Fin 2 → Fin 8 → mxxMat1) × Int × Unit) (outputs : mxxMat1) : Prop :=
  let _params := params
  let _backend := backend
  let w_0_0 : Fin 2 → Fin 8 → mxxMat1 := inputs.1
  let w_2_0 : Int := inputs.2.1
  let w_1_0 : Int := (Int.ofNat i_0)
  let w_3_0 : Int := (w_1_0 / w_2_0)
  ∃ (w_4_0 : Fin 8 → mxxMat1),
    let w_5_0 : Int := (w_1_0 % w_2_0)
    ∃ (w_6_0 : mxxMat1),
      parallel_generatedRoot_154.constraints_0 w_0_0 w_2_0 w_3_0 w_4_0 w_5_0 w_6_0 outputs

abbrev parallel_generatedRoot_156.constraints_0 (w_0_0 : Fin 2 → Fin 8 → mxxMat1) (w_2_0 : Int) (w_3_0 : Int) (w_4_0 : Fin 8 → mxxMat1) (w_5_0 : Int) (w_6_0 : mxxMat1) (outputs : mxxMat1) : Prop :=
  w_2_0 ≠ 0 ∧
  0 ≤ w_3_0 ∧
  w_3_0 < 2 ∧
  MxxRuntime.familyGetDynamic w_0_0 w_3_0 w_4_0 ∧
  w_2_0 ≠ 0 ∧
  0 ≤ w_5_0 ∧
  w_5_0 < 8 ∧
  MxxRuntime.familyGetDynamic w_4_0 w_5_0 w_6_0 ∧
  outputs = w_6_0

def parallel_generatedRoot_156 (backend : MxxRuntime.BackendContext) (_ : MxxRuntime.HashModel) (params : Params) (i_0 : Nat) (inputs : (Fin 2 → Fin 8 → mxxMat1) × Int × Unit) (outputs : mxxMat1) : Prop :=
  let _params := params
  let _backend := backend
  let w_0_0 : Fin 2 → Fin 8 → mxxMat1 := inputs.1
  let w_2_0 : Int := inputs.2.1
  let w_1_0 : Int := (Int.ofNat i_0)
  let w_3_0 : Int := (w_1_0 / w_2_0)
  ∃ (w_4_0 : Fin 8 → mxxMat1),
    let w_5_0 : Int := (w_1_0 % w_2_0)
    ∃ (w_6_0 : mxxMat1),
      parallel_generatedRoot_156.constraints_0 w_0_0 w_2_0 w_3_0 w_4_0 w_5_0 w_6_0 outputs

abbrev parallel_generatedRoot_158.constraints_0 (w_0_0 : Fin 2 → Fin 270 → mxxMat7) (w_2_0 : Int) (w_3_0 : Int) (w_4_0 : Fin 270 → mxxMat7) (w_5_0 : Int) (w_6_0 : mxxMat7) (outputs : mxxMat7) : Prop :=
  w_2_0 ≠ 0 ∧
  0 ≤ w_3_0 ∧
  w_3_0 < 2 ∧
  MxxRuntime.familyGetDynamic w_0_0 w_3_0 w_4_0 ∧
  w_2_0 ≠ 0 ∧
  0 ≤ w_5_0 ∧
  w_5_0 < 270 ∧
  MxxRuntime.familyGetDynamic w_4_0 w_5_0 w_6_0 ∧
  outputs = w_6_0

def parallel_generatedRoot_158 (backend : MxxRuntime.BackendContext) (_ : MxxRuntime.HashModel) (params : Params) (i_0 : Nat) (inputs : (Fin 2 → Fin 270 → mxxMat7) × Int × Unit) (outputs : mxxMat7) : Prop :=
  let _params := params
  let _backend := backend
  let w_0_0 : Fin 2 → Fin 270 → mxxMat7 := inputs.1
  let w_2_0 : Int := inputs.2.1
  let w_1_0 : Int := (Int.ofNat i_0)
  let w_3_0 : Int := (w_1_0 / w_2_0)
  ∃ (w_4_0 : Fin 270 → mxxMat7),
    let w_5_0 : Int := (w_1_0 % w_2_0)
    ∃ (w_6_0 : mxxMat7),
      parallel_generatedRoot_158.constraints_0 w_0_0 w_2_0 w_3_0 w_4_0 w_5_0 w_6_0 outputs

abbrev parallel_generatedRoot_160.constraints_0 (w_0_0 : Fin 2 → Fin 2000 → mxxMat7) (w_2_0 : Int) (w_3_0 : Int) (w_4_0 : Fin 2000 → mxxMat7) (w_5_0 : Int) (w_6_0 : mxxMat7) (outputs : mxxMat7) : Prop :=
  w_2_0 ≠ 0 ∧
  0 ≤ w_3_0 ∧
  w_3_0 < 2 ∧
  MxxRuntime.familyGetDynamic w_0_0 w_3_0 w_4_0 ∧
  w_2_0 ≠ 0 ∧
  0 ≤ w_5_0 ∧
  w_5_0 < 2000 ∧
  MxxRuntime.familyGetDynamic w_4_0 w_5_0 w_6_0 ∧
  outputs = w_6_0

def parallel_generatedRoot_160 (backend : MxxRuntime.BackendContext) (_ : MxxRuntime.HashModel) (params : Params) (i_0 : Nat) (inputs : (Fin 2 → Fin 2000 → mxxMat7) × Int × Unit) (outputs : mxxMat7) : Prop :=
  let _params := params
  let _backend := backend
  let w_0_0 : Fin 2 → Fin 2000 → mxxMat7 := inputs.1
  let w_2_0 : Int := inputs.2.1
  let w_1_0 : Int := (Int.ofNat i_0)
  let w_3_0 : Int := (w_1_0 / w_2_0)
  ∃ (w_4_0 : Fin 2000 → mxxMat7),
    let w_5_0 : Int := (w_1_0 % w_2_0)
    ∃ (w_6_0 : mxxMat7),
      parallel_generatedRoot_160.constraints_0 w_0_0 w_2_0 w_3_0 w_4_0 w_5_0 w_6_0 outputs

abbrev parallel_generatedRoot_162.constraints_0 (w_0_0 : Fin 2 → Fin 2000 → mxxMat7) (w_2_0 : Int) (w_3_0 : Int) (w_4_0 : Fin 2000 → mxxMat7) (w_5_0 : Int) (w_6_0 : mxxMat7) (outputs : mxxMat7) : Prop :=
  w_2_0 ≠ 0 ∧
  0 ≤ w_3_0 ∧
  w_3_0 < 2 ∧
  MxxRuntime.familyGetDynamic w_0_0 w_3_0 w_4_0 ∧
  w_2_0 ≠ 0 ∧
  0 ≤ w_5_0 ∧
  w_5_0 < 2000 ∧
  MxxRuntime.familyGetDynamic w_4_0 w_5_0 w_6_0 ∧
  outputs = w_6_0

def parallel_generatedRoot_162 (backend : MxxRuntime.BackendContext) (_ : MxxRuntime.HashModel) (params : Params) (i_0 : Nat) (inputs : (Fin 2 → Fin 2000 → mxxMat7) × Int × Unit) (outputs : mxxMat7) : Prop :=
  let _params := params
  let _backend := backend
  let w_0_0 : Fin 2 → Fin 2000 → mxxMat7 := inputs.1
  let w_2_0 : Int := inputs.2.1
  let w_1_0 : Int := (Int.ofNat i_0)
  let w_3_0 : Int := (w_1_0 / w_2_0)
  ∃ (w_4_0 : Fin 2000 → mxxMat7),
    let w_5_0 : Int := (w_1_0 % w_2_0)
    ∃ (w_6_0 : mxxMat7),
      parallel_generatedRoot_162.constraints_0 w_0_0 w_2_0 w_3_0 w_4_0 w_5_0 w_6_0 outputs

abbrev parallel_generatedRoot_164.constraints_0 (w_0_0 : Fin 2 → Fin 250 → mxxMat7) (w_2_0 : Int) (w_3_0 : Int) (w_4_0 : Fin 250 → mxxMat7) (w_5_0 : Int) (w_6_0 : mxxMat7) (outputs : mxxMat7) : Prop :=
  w_2_0 ≠ 0 ∧
  0 ≤ w_3_0 ∧
  w_3_0 < 2 ∧
  MxxRuntime.familyGetDynamic w_0_0 w_3_0 w_4_0 ∧
  w_2_0 ≠ 0 ∧
  0 ≤ w_5_0 ∧
  w_5_0 < 250 ∧
  MxxRuntime.familyGetDynamic w_4_0 w_5_0 w_6_0 ∧
  outputs = w_6_0

def parallel_generatedRoot_164 (backend : MxxRuntime.BackendContext) (_ : MxxRuntime.HashModel) (params : Params) (i_0 : Nat) (inputs : (Fin 2 → Fin 250 → mxxMat7) × Int × Unit) (outputs : mxxMat7) : Prop :=
  let _params := params
  let _backend := backend
  let w_0_0 : Fin 2 → Fin 250 → mxxMat7 := inputs.1
  let w_2_0 : Int := inputs.2.1
  let w_1_0 : Int := (Int.ofNat i_0)
  let w_3_0 : Int := (w_1_0 / w_2_0)
  ∃ (w_4_0 : Fin 250 → mxxMat7),
    let w_5_0 : Int := (w_1_0 % w_2_0)
    ∃ (w_6_0 : mxxMat7),
      parallel_generatedRoot_164.constraints_0 w_0_0 w_2_0 w_3_0 w_4_0 w_5_0 w_6_0 outputs

abbrev parallel_generatedRoot_166.constraints_0 (w_0_0 : Fin 2 → Fin 250 → mxxMat7) (w_2_0 : Int) (w_3_0 : Int) (w_4_0 : Fin 250 → mxxMat7) (w_5_0 : Int) (w_6_0 : mxxMat7) (outputs : mxxMat7) : Prop :=
  w_2_0 ≠ 0 ∧
  0 ≤ w_3_0 ∧
  w_3_0 < 2 ∧
  MxxRuntime.familyGetDynamic w_0_0 w_3_0 w_4_0 ∧
  w_2_0 ≠ 0 ∧
  0 ≤ w_5_0 ∧
  w_5_0 < 250 ∧
  MxxRuntime.familyGetDynamic w_4_0 w_5_0 w_6_0 ∧
  outputs = w_6_0

def parallel_generatedRoot_166 (backend : MxxRuntime.BackendContext) (_ : MxxRuntime.HashModel) (params : Params) (i_0 : Nat) (inputs : (Fin 2 → Fin 250 → mxxMat7) × Int × Unit) (outputs : mxxMat7) : Prop :=
  let _params := params
  let _backend := backend
  let w_0_0 : Fin 2 → Fin 250 → mxxMat7 := inputs.1
  let w_2_0 : Int := inputs.2.1
  let w_1_0 : Int := (Int.ofNat i_0)
  let w_3_0 : Int := (w_1_0 / w_2_0)
  ∃ (w_4_0 : Fin 250 → mxxMat7),
    let w_5_0 : Int := (w_1_0 % w_2_0)
    ∃ (w_6_0 : mxxMat7),
      parallel_generatedRoot_166.constraints_0 w_0_0 w_2_0 w_3_0 w_4_0 w_5_0 w_6_0 outputs

abbrev parallel_generatedRoot_168.constraints_0 (w_0_0 : Fin 2 → Fin 250 → mxxMat7) (w_2_0 : Int) (w_3_0 : Int) (w_4_0 : Fin 250 → mxxMat7) (w_5_0 : Int) (w_6_0 : mxxMat7) (outputs : mxxMat7) : Prop :=
  w_2_0 ≠ 0 ∧
  0 ≤ w_3_0 ∧
  w_3_0 < 2 ∧
  MxxRuntime.familyGetDynamic w_0_0 w_3_0 w_4_0 ∧
  w_2_0 ≠ 0 ∧
  0 ≤ w_5_0 ∧
  w_5_0 < 250 ∧
  MxxRuntime.familyGetDynamic w_4_0 w_5_0 w_6_0 ∧
  outputs = w_6_0

def parallel_generatedRoot_168 (backend : MxxRuntime.BackendContext) (_ : MxxRuntime.HashModel) (params : Params) (i_0 : Nat) (inputs : (Fin 2 → Fin 250 → mxxMat7) × Int × Unit) (outputs : mxxMat7) : Prop :=
  let _params := params
  let _backend := backend
  let w_0_0 : Fin 2 → Fin 250 → mxxMat7 := inputs.1
  let w_2_0 : Int := inputs.2.1
  let w_1_0 : Int := (Int.ofNat i_0)
  let w_3_0 : Int := (w_1_0 / w_2_0)
  ∃ (w_4_0 : Fin 250 → mxxMat7),
    let w_5_0 : Int := (w_1_0 % w_2_0)
    ∃ (w_6_0 : mxxMat7),
      parallel_generatedRoot_168.constraints_0 w_0_0 w_2_0 w_3_0 w_4_0 w_5_0 w_6_0 outputs

abbrev parallel_generatedRoot_170.constraints_0 (w_0_0 : Fin 2 → Fin 250 → mxxMat7) (w_2_0 : Int) (w_3_0 : Int) (w_4_0 : Fin 250 → mxxMat7) (w_5_0 : Int) (w_6_0 : mxxMat7) (outputs : mxxMat7) : Prop :=
  w_2_0 ≠ 0 ∧
  0 ≤ w_3_0 ∧
  w_3_0 < 2 ∧
  MxxRuntime.familyGetDynamic w_0_0 w_3_0 w_4_0 ∧
  w_2_0 ≠ 0 ∧
  0 ≤ w_5_0 ∧
  w_5_0 < 250 ∧
  MxxRuntime.familyGetDynamic w_4_0 w_5_0 w_6_0 ∧
  outputs = w_6_0

def parallel_generatedRoot_170 (backend : MxxRuntime.BackendContext) (_ : MxxRuntime.HashModel) (params : Params) (i_0 : Nat) (inputs : (Fin 2 → Fin 250 → mxxMat7) × Int × Unit) (outputs : mxxMat7) : Prop :=
  let _params := params
  let _backend := backend
  let w_0_0 : Fin 2 → Fin 250 → mxxMat7 := inputs.1
  let w_2_0 : Int := inputs.2.1
  let w_1_0 : Int := (Int.ofNat i_0)
  let w_3_0 : Int := (w_1_0 / w_2_0)
  ∃ (w_4_0 : Fin 250 → mxxMat7),
    let w_5_0 : Int := (w_1_0 % w_2_0)
    ∃ (w_6_0 : mxxMat7),
      parallel_generatedRoot_170.constraints_0 w_0_0 w_2_0 w_3_0 w_4_0 w_5_0 w_6_0 outputs

abbrev parallel_generatedRoot_172.constraints_0 (w_0_0 : Fin 2 → Fin 1 → mxxMat1) (w_2_0 : Int) (w_3_0 : Int) (w_4_0 : Fin 1 → mxxMat1) (w_5_0 : Int) (w_6_0 : mxxMat1) (outputs : mxxMat1) : Prop :=
  w_2_0 ≠ 0 ∧
  0 ≤ w_3_0 ∧
  w_3_0 < 2 ∧
  MxxRuntime.familyGetDynamic w_0_0 w_3_0 w_4_0 ∧
  w_2_0 ≠ 0 ∧
  0 ≤ w_5_0 ∧
  w_5_0 < 1 ∧
  MxxRuntime.familyGetDynamic w_4_0 w_5_0 w_6_0 ∧
  outputs = w_6_0

def parallel_generatedRoot_172 (backend : MxxRuntime.BackendContext) (_ : MxxRuntime.HashModel) (params : Params) (i_0 : Nat) (inputs : (Fin 2 → Fin 1 → mxxMat1) × Int × Unit) (outputs : mxxMat1) : Prop :=
  let _params := params
  let _backend := backend
  let w_0_0 : Fin 2 → Fin 1 → mxxMat1 := inputs.1
  let w_2_0 : Int := inputs.2.1
  let w_1_0 : Int := (Int.ofNat i_0)
  let w_3_0 : Int := (w_1_0 / w_2_0)
  ∃ (w_4_0 : Fin 1 → mxxMat1),
    let w_5_0 : Int := (w_1_0 % w_2_0)
    ∃ (w_6_0 : mxxMat1),
      parallel_generatedRoot_172.constraints_0 w_0_0 w_2_0 w_3_0 w_4_0 w_5_0 w_6_0 outputs

abbrev parallel_generatedRoot_174.constraints_0 (w_0_0 : Fin 2 → Fin 1 → mxxMat1) (w_2_0 : Int) (w_3_0 : Int) (w_4_0 : Fin 1 → mxxMat1) (w_5_0 : Int) (w_6_0 : mxxMat1) (outputs : mxxMat1) : Prop :=
  w_2_0 ≠ 0 ∧
  0 ≤ w_3_0 ∧
  w_3_0 < 2 ∧
  MxxRuntime.familyGetDynamic w_0_0 w_3_0 w_4_0 ∧
  w_2_0 ≠ 0 ∧
  0 ≤ w_5_0 ∧
  w_5_0 < 1 ∧
  MxxRuntime.familyGetDynamic w_4_0 w_5_0 w_6_0 ∧
  outputs = w_6_0

def parallel_generatedRoot_174 (backend : MxxRuntime.BackendContext) (_ : MxxRuntime.HashModel) (params : Params) (i_0 : Nat) (inputs : (Fin 2 → Fin 1 → mxxMat1) × Int × Unit) (outputs : mxxMat1) : Prop :=
  let _params := params
  let _backend := backend
  let w_0_0 : Fin 2 → Fin 1 → mxxMat1 := inputs.1
  let w_2_0 : Int := inputs.2.1
  let w_1_0 : Int := (Int.ofNat i_0)
  let w_3_0 : Int := (w_1_0 / w_2_0)
  ∃ (w_4_0 : Fin 1 → mxxMat1),
    let w_5_0 : Int := (w_1_0 % w_2_0)
    ∃ (w_6_0 : mxxMat1),
      parallel_generatedRoot_174.constraints_0 w_0_0 w_2_0 w_3_0 w_4_0 w_5_0 w_6_0 outputs

abbrev parallel_generatedRoot_176.constraints_0 (w_0_0 : Fin 2 → Fin 16 → mxxMat1) (w_2_0 : Int) (w_3_0 : Int) (w_4_0 : Fin 16 → mxxMat1) (w_5_0 : Int) (w_6_0 : mxxMat1) (outputs : mxxMat1) : Prop :=
  w_2_0 ≠ 0 ∧
  0 ≤ w_3_0 ∧
  w_3_0 < 2 ∧
  MxxRuntime.familyGetDynamic w_0_0 w_3_0 w_4_0 ∧
  w_2_0 ≠ 0 ∧
  0 ≤ w_5_0 ∧
  w_5_0 < 16 ∧
  MxxRuntime.familyGetDynamic w_4_0 w_5_0 w_6_0 ∧
  outputs = w_6_0

def parallel_generatedRoot_176 (backend : MxxRuntime.BackendContext) (_ : MxxRuntime.HashModel) (params : Params) (i_0 : Nat) (inputs : (Fin 2 → Fin 16 → mxxMat1) × Int × Unit) (outputs : mxxMat1) : Prop :=
  let _params := params
  let _backend := backend
  let w_0_0 : Fin 2 → Fin 16 → mxxMat1 := inputs.1
  let w_2_0 : Int := inputs.2.1
  let w_1_0 : Int := (Int.ofNat i_0)
  let w_3_0 : Int := (w_1_0 / w_2_0)
  ∃ (w_4_0 : Fin 16 → mxxMat1),
    let w_5_0 : Int := (w_1_0 % w_2_0)
    ∃ (w_6_0 : mxxMat1),
      parallel_generatedRoot_176.constraints_0 w_0_0 w_2_0 w_3_0 w_4_0 w_5_0 w_6_0 outputs

abbrev parallel_generatedRoot_178.constraints_0 (w_0_0 : Fin 2 → Fin 16 → mxxMat1) (w_2_0 : Int) (w_3_0 : Int) (w_4_0 : Fin 16 → mxxMat1) (w_5_0 : Int) (w_6_0 : mxxMat1) (outputs : mxxMat1) : Prop :=
  w_2_0 ≠ 0 ∧
  0 ≤ w_3_0 ∧
  w_3_0 < 2 ∧
  MxxRuntime.familyGetDynamic w_0_0 w_3_0 w_4_0 ∧
  w_2_0 ≠ 0 ∧
  0 ≤ w_5_0 ∧
  w_5_0 < 16 ∧
  MxxRuntime.familyGetDynamic w_4_0 w_5_0 w_6_0 ∧
  outputs = w_6_0

def parallel_generatedRoot_178 (backend : MxxRuntime.BackendContext) (_ : MxxRuntime.HashModel) (params : Params) (i_0 : Nat) (inputs : (Fin 2 → Fin 16 → mxxMat1) × Int × Unit) (outputs : mxxMat1) : Prop :=
  let _params := params
  let _backend := backend
  let w_0_0 : Fin 2 → Fin 16 → mxxMat1 := inputs.1
  let w_2_0 : Int := inputs.2.1
  let w_1_0 : Int := (Int.ofNat i_0)
  let w_3_0 : Int := (w_1_0 / w_2_0)
  ∃ (w_4_0 : Fin 16 → mxxMat1),
    let w_5_0 : Int := (w_1_0 % w_2_0)
    ∃ (w_6_0 : mxxMat1),
      parallel_generatedRoot_178.constraints_0 w_0_0 w_2_0 w_3_0 w_4_0 w_5_0 w_6_0 outputs

abbrev parallel_generatedRoot_180.constraints_0 (w_0_0 : Fin 2 → Fin 16 → mxxMat1) (w_2_0 : Int) (w_3_0 : Int) (w_4_0 : Fin 16 → mxxMat1) (w_5_0 : Int) (w_6_0 : mxxMat1) (outputs : mxxMat1) : Prop :=
  w_2_0 ≠ 0 ∧
  0 ≤ w_3_0 ∧
  w_3_0 < 2 ∧
  MxxRuntime.familyGetDynamic w_0_0 w_3_0 w_4_0 ∧
  w_2_0 ≠ 0 ∧
  0 ≤ w_5_0 ∧
  w_5_0 < 16 ∧
  MxxRuntime.familyGetDynamic w_4_0 w_5_0 w_6_0 ∧
  outputs = w_6_0

def parallel_generatedRoot_180 (backend : MxxRuntime.BackendContext) (_ : MxxRuntime.HashModel) (params : Params) (i_0 : Nat) (inputs : (Fin 2 → Fin 16 → mxxMat1) × Int × Unit) (outputs : mxxMat1) : Prop :=
  let _params := params
  let _backend := backend
  let w_0_0 : Fin 2 → Fin 16 → mxxMat1 := inputs.1
  let w_2_0 : Int := inputs.2.1
  let w_1_0 : Int := (Int.ofNat i_0)
  let w_3_0 : Int := (w_1_0 / w_2_0)
  ∃ (w_4_0 : Fin 16 → mxxMat1),
    let w_5_0 : Int := (w_1_0 % w_2_0)
    ∃ (w_6_0 : mxxMat1),
      parallel_generatedRoot_180.constraints_0 w_0_0 w_2_0 w_3_0 w_4_0 w_5_0 w_6_0 outputs

abbrev parallel_generatedRoot_182.constraints_0 (w_0_0 : Fin 2 → Fin 16 → mxxMat1) (w_2_0 : Int) (w_3_0 : Int) (w_4_0 : Fin 16 → mxxMat1) (w_5_0 : Int) (w_6_0 : mxxMat1) (outputs : mxxMat1) : Prop :=
  w_2_0 ≠ 0 ∧
  0 ≤ w_3_0 ∧
  w_3_0 < 2 ∧
  MxxRuntime.familyGetDynamic w_0_0 w_3_0 w_4_0 ∧
  w_2_0 ≠ 0 ∧
  0 ≤ w_5_0 ∧
  w_5_0 < 16 ∧
  MxxRuntime.familyGetDynamic w_4_0 w_5_0 w_6_0 ∧
  outputs = w_6_0

def parallel_generatedRoot_182 (backend : MxxRuntime.BackendContext) (_ : MxxRuntime.HashModel) (params : Params) (i_0 : Nat) (inputs : (Fin 2 → Fin 16 → mxxMat1) × Int × Unit) (outputs : mxxMat1) : Prop :=
  let _params := params
  let _backend := backend
  let w_0_0 : Fin 2 → Fin 16 → mxxMat1 := inputs.1
  let w_2_0 : Int := inputs.2.1
  let w_1_0 : Int := (Int.ofNat i_0)
  let w_3_0 : Int := (w_1_0 / w_2_0)
  ∃ (w_4_0 : Fin 16 → mxxMat1),
    let w_5_0 : Int := (w_1_0 % w_2_0)
    ∃ (w_6_0 : mxxMat1),
      parallel_generatedRoot_182.constraints_0 w_0_0 w_2_0 w_3_0 w_4_0 w_5_0 w_6_0 outputs

abbrev parallel_generatedRoot_184.constraints_0 (w_0_0 : Fin 2 → Fin 17600 → mxxMat1) (w_2_0 : Int) (w_3_0 : Int) (w_4_0 : Fin 17600 → mxxMat1) (w_5_0 : Int) (w_6_0 : mxxMat1) (outputs : mxxMat1) : Prop :=
  w_2_0 ≠ 0 ∧
  0 ≤ w_3_0 ∧
  w_3_0 < 2 ∧
  MxxRuntime.familyGetDynamic w_0_0 w_3_0 w_4_0 ∧
  w_2_0 ≠ 0 ∧
  0 ≤ w_5_0 ∧
  w_5_0 < 17600 ∧
  MxxRuntime.familyGetDynamic w_4_0 w_5_0 w_6_0 ∧
  outputs = w_6_0

def parallel_generatedRoot_184 (backend : MxxRuntime.BackendContext) (_ : MxxRuntime.HashModel) (params : Params) (i_0 : Nat) (inputs : (Fin 2 → Fin 17600 → mxxMat1) × Int × Unit) (outputs : mxxMat1) : Prop :=
  let _params := params
  let _backend := backend
  let w_0_0 : Fin 2 → Fin 17600 → mxxMat1 := inputs.1
  let w_2_0 : Int := inputs.2.1
  let w_1_0 : Int := (Int.ofNat i_0)
  let w_3_0 : Int := (w_1_0 / w_2_0)
  ∃ (w_4_0 : Fin 17600 → mxxMat1),
    let w_5_0 : Int := (w_1_0 % w_2_0)
    ∃ (w_6_0 : mxxMat1),
      parallel_generatedRoot_184.constraints_0 w_0_0 w_2_0 w_3_0 w_4_0 w_5_0 w_6_0 outputs

abbrev parallel_generatedRoot_186.constraints_0 (w_0_0 : Fin 2 → Fin 17600 → mxxMat1) (w_2_0 : Int) (w_3_0 : Int) (w_4_0 : Fin 17600 → mxxMat1) (w_5_0 : Int) (w_6_0 : mxxMat1) (outputs : mxxMat1) : Prop :=
  w_2_0 ≠ 0 ∧
  0 ≤ w_3_0 ∧
  w_3_0 < 2 ∧
  MxxRuntime.familyGetDynamic w_0_0 w_3_0 w_4_0 ∧
  w_2_0 ≠ 0 ∧
  0 ≤ w_5_0 ∧
  w_5_0 < 17600 ∧
  MxxRuntime.familyGetDynamic w_4_0 w_5_0 w_6_0 ∧
  outputs = w_6_0

def parallel_generatedRoot_186 (backend : MxxRuntime.BackendContext) (_ : MxxRuntime.HashModel) (params : Params) (i_0 : Nat) (inputs : (Fin 2 → Fin 17600 → mxxMat1) × Int × Unit) (outputs : mxxMat1) : Prop :=
  let _params := params
  let _backend := backend
  let w_0_0 : Fin 2 → Fin 17600 → mxxMat1 := inputs.1
  let w_2_0 : Int := inputs.2.1
  let w_1_0 : Int := (Int.ofNat i_0)
  let w_3_0 : Int := (w_1_0 / w_2_0)
  ∃ (w_4_0 : Fin 17600 → mxxMat1),
    let w_5_0 : Int := (w_1_0 % w_2_0)
    ∃ (w_6_0 : mxxMat1),
      parallel_generatedRoot_186.constraints_0 w_0_0 w_2_0 w_3_0 w_4_0 w_5_0 w_6_0 outputs

abbrev parallel_generatedRoot_188.constraints_0 (w_0_0 : Fin 2 → Fin 17600 → mxxMat1) (w_2_0 : Int) (w_3_0 : Int) (w_4_0 : Fin 17600 → mxxMat1) (w_5_0 : Int) (w_6_0 : mxxMat1) (outputs : mxxMat1) : Prop :=
  w_2_0 ≠ 0 ∧
  0 ≤ w_3_0 ∧
  w_3_0 < 2 ∧
  MxxRuntime.familyGetDynamic w_0_0 w_3_0 w_4_0 ∧
  w_2_0 ≠ 0 ∧
  0 ≤ w_5_0 ∧
  w_5_0 < 17600 ∧
  MxxRuntime.familyGetDynamic w_4_0 w_5_0 w_6_0 ∧
  outputs = w_6_0

def parallel_generatedRoot_188 (backend : MxxRuntime.BackendContext) (_ : MxxRuntime.HashModel) (params : Params) (i_0 : Nat) (inputs : (Fin 2 → Fin 17600 → mxxMat1) × Int × Unit) (outputs : mxxMat1) : Prop :=
  let _params := params
  let _backend := backend
  let w_0_0 : Fin 2 → Fin 17600 → mxxMat1 := inputs.1
  let w_2_0 : Int := inputs.2.1
  let w_1_0 : Int := (Int.ofNat i_0)
  let w_3_0 : Int := (w_1_0 / w_2_0)
  ∃ (w_4_0 : Fin 17600 → mxxMat1),
    let w_5_0 : Int := (w_1_0 % w_2_0)
    ∃ (w_6_0 : mxxMat1),
      parallel_generatedRoot_188.constraints_0 w_0_0 w_2_0 w_3_0 w_4_0 w_5_0 w_6_0 outputs

abbrev parallel_generatedRoot_190.constraints_0 (w_0_0 : Fin 2 → Fin 17600 → mxxMat1) (w_2_0 : Int) (w_3_0 : Int) (w_4_0 : Fin 17600 → mxxMat1) (w_5_0 : Int) (w_6_0 : mxxMat1) (outputs : mxxMat1) : Prop :=
  w_2_0 ≠ 0 ∧
  0 ≤ w_3_0 ∧
  w_3_0 < 2 ∧
  MxxRuntime.familyGetDynamic w_0_0 w_3_0 w_4_0 ∧
  w_2_0 ≠ 0 ∧
  0 ≤ w_5_0 ∧
  w_5_0 < 17600 ∧
  MxxRuntime.familyGetDynamic w_4_0 w_5_0 w_6_0 ∧
  outputs = w_6_0

def parallel_generatedRoot_190 (backend : MxxRuntime.BackendContext) (_ : MxxRuntime.HashModel) (params : Params) (i_0 : Nat) (inputs : (Fin 2 → Fin 17600 → mxxMat1) × Int × Unit) (outputs : mxxMat1) : Prop :=
  let _params := params
  let _backend := backend
  let w_0_0 : Fin 2 → Fin 17600 → mxxMat1 := inputs.1
  let w_2_0 : Int := inputs.2.1
  let w_1_0 : Int := (Int.ofNat i_0)
  let w_3_0 : Int := (w_1_0 / w_2_0)
  ∃ (w_4_0 : Fin 17600 → mxxMat1),
    let w_5_0 : Int := (w_1_0 % w_2_0)
    ∃ (w_6_0 : mxxMat1),
      parallel_generatedRoot_190.constraints_0 w_0_0 w_2_0 w_3_0 w_4_0 w_5_0 w_6_0 outputs

abbrev parallel_generatedRoot_192.constraints_0 (w_0_0 : Fin 2 → Fin 88000 → mxxMat1) (w_2_0 : Int) (w_3_0 : Int) (w_4_0 : Fin 88000 → mxxMat1) (w_5_0 : Int) (w_6_0 : mxxMat1) (outputs : mxxMat1) : Prop :=
  w_2_0 ≠ 0 ∧
  0 ≤ w_3_0 ∧
  w_3_0 < 2 ∧
  MxxRuntime.familyGetDynamic w_0_0 w_3_0 w_4_0 ∧
  w_2_0 ≠ 0 ∧
  0 ≤ w_5_0 ∧
  w_5_0 < 88000 ∧
  MxxRuntime.familyGetDynamic w_4_0 w_5_0 w_6_0 ∧
  outputs = w_6_0

def parallel_generatedRoot_192 (backend : MxxRuntime.BackendContext) (_ : MxxRuntime.HashModel) (params : Params) (i_0 : Nat) (inputs : (Fin 2 → Fin 88000 → mxxMat1) × Int × Unit) (outputs : mxxMat1) : Prop :=
  let _params := params
  let _backend := backend
  let w_0_0 : Fin 2 → Fin 88000 → mxxMat1 := inputs.1
  let w_2_0 : Int := inputs.2.1
  let w_1_0 : Int := (Int.ofNat i_0)
  let w_3_0 : Int := (w_1_0 / w_2_0)
  ∃ (w_4_0 : Fin 88000 → mxxMat1),
    let w_5_0 : Int := (w_1_0 % w_2_0)
    ∃ (w_6_0 : mxxMat1),
      parallel_generatedRoot_192.constraints_0 w_0_0 w_2_0 w_3_0 w_4_0 w_5_0 w_6_0 outputs

abbrev parallel_generatedRoot_194.constraints_0 (w_0_0 : Fin 2 → Fin 88000 → mxxMat1) (w_2_0 : Int) (w_3_0 : Int) (w_4_0 : Fin 88000 → mxxMat1) (w_5_0 : Int) (w_6_0 : mxxMat1) (outputs : mxxMat1) : Prop :=
  w_2_0 ≠ 0 ∧
  0 ≤ w_3_0 ∧
  w_3_0 < 2 ∧
  MxxRuntime.familyGetDynamic w_0_0 w_3_0 w_4_0 ∧
  w_2_0 ≠ 0 ∧
  0 ≤ w_5_0 ∧
  w_5_0 < 88000 ∧
  MxxRuntime.familyGetDynamic w_4_0 w_5_0 w_6_0 ∧
  outputs = w_6_0

def parallel_generatedRoot_194 (backend : MxxRuntime.BackendContext) (_ : MxxRuntime.HashModel) (params : Params) (i_0 : Nat) (inputs : (Fin 2 → Fin 88000 → mxxMat1) × Int × Unit) (outputs : mxxMat1) : Prop :=
  let _params := params
  let _backend := backend
  let w_0_0 : Fin 2 → Fin 88000 → mxxMat1 := inputs.1
  let w_2_0 : Int := inputs.2.1
  let w_1_0 : Int := (Int.ofNat i_0)
  let w_3_0 : Int := (w_1_0 / w_2_0)
  ∃ (w_4_0 : Fin 88000 → mxxMat1),
    let w_5_0 : Int := (w_1_0 % w_2_0)
    ∃ (w_6_0 : mxxMat1),
      parallel_generatedRoot_194.constraints_0 w_0_0 w_2_0 w_3_0 w_4_0 w_5_0 w_6_0 outputs

abbrev parallel_generatedRoot_196.constraints_0 (w_0_0 : Fin 2 → Fin 88000 → mxxMat1) (w_2_0 : Int) (w_3_0 : Int) (w_4_0 : Fin 88000 → mxxMat1) (w_5_0 : Int) (w_6_0 : mxxMat1) (outputs : mxxMat1) : Prop :=
  w_2_0 ≠ 0 ∧
  0 ≤ w_3_0 ∧
  w_3_0 < 2 ∧
  MxxRuntime.familyGetDynamic w_0_0 w_3_0 w_4_0 ∧
  w_2_0 ≠ 0 ∧
  0 ≤ w_5_0 ∧
  w_5_0 < 88000 ∧
  MxxRuntime.familyGetDynamic w_4_0 w_5_0 w_6_0 ∧
  outputs = w_6_0

def parallel_generatedRoot_196 (backend : MxxRuntime.BackendContext) (_ : MxxRuntime.HashModel) (params : Params) (i_0 : Nat) (inputs : (Fin 2 → Fin 88000 → mxxMat1) × Int × Unit) (outputs : mxxMat1) : Prop :=
  let _params := params
  let _backend := backend
  let w_0_0 : Fin 2 → Fin 88000 → mxxMat1 := inputs.1
  let w_2_0 : Int := inputs.2.1
  let w_1_0 : Int := (Int.ofNat i_0)
  let w_3_0 : Int := (w_1_0 / w_2_0)
  ∃ (w_4_0 : Fin 88000 → mxxMat1),
    let w_5_0 : Int := (w_1_0 % w_2_0)
    ∃ (w_6_0 : mxxMat1),
      parallel_generatedRoot_196.constraints_0 w_0_0 w_2_0 w_3_0 w_4_0 w_5_0 w_6_0 outputs

abbrev parallel_generatedRoot_198.constraints_0 (w_0_0 : Fin 2 → Fin 88000 → mxxMat1) (w_2_0 : Int) (w_3_0 : Int) (w_4_0 : Fin 88000 → mxxMat1) (w_5_0 : Int) (w_6_0 : mxxMat1) (outputs : mxxMat1) : Prop :=
  w_2_0 ≠ 0 ∧
  0 ≤ w_3_0 ∧
  w_3_0 < 2 ∧
  MxxRuntime.familyGetDynamic w_0_0 w_3_0 w_4_0 ∧
  w_2_0 ≠ 0 ∧
  0 ≤ w_5_0 ∧
  w_5_0 < 88000 ∧
  MxxRuntime.familyGetDynamic w_4_0 w_5_0 w_6_0 ∧
  outputs = w_6_0

def parallel_generatedRoot_198 (backend : MxxRuntime.BackendContext) (_ : MxxRuntime.HashModel) (params : Params) (i_0 : Nat) (inputs : (Fin 2 → Fin 88000 → mxxMat1) × Int × Unit) (outputs : mxxMat1) : Prop :=
  let _params := params
  let _backend := backend
  let w_0_0 : Fin 2 → Fin 88000 → mxxMat1 := inputs.1
  let w_2_0 : Int := inputs.2.1
  let w_1_0 : Int := (Int.ofNat i_0)
  let w_3_0 : Int := (w_1_0 / w_2_0)
  ∃ (w_4_0 : Fin 88000 → mxxMat1),
    let w_5_0 : Int := (w_1_0 % w_2_0)
    ∃ (w_6_0 : mxxMat1),
      parallel_generatedRoot_198.constraints_0 w_0_0 w_2_0 w_3_0 w_4_0 w_5_0 w_6_0 outputs

abbrev generatedRoot.OutputType : Type :=
  (Fin 1 → mxxMat0) × (Fin 640 → mxxMat1) × (Fin 640 → mxxMat1) × (Fin 640 → mxxMat1) × (Fin 640 → mxxMat1) × (Fin 3200 → mxxMat1) × (Fin 3200 → mxxMat1) × (Fin 3200 → mxxMat1) × (Fin 3200 → mxxMat1) × (Fin 2 → mxxMat1) × (Fin 2 → mxxMat1) × (Fin 2 → mxxMat1) × (Fin 2 → mxxMat1) × (Fin 16 → mxxMat1) × (Fin 16 → mxxMat1) × (Fin 16 → mxxMat1) × (Fin 16 → mxxMat1) × (Fin 1 → mxxMat1) × (Fin 1 → mxxMat1) × (Fin 1 → mxxMat1) × (Fin 1 → mxxMat1) × (Fin 1 → mxxMat6) × (Fin 1 → mxxMat1) × (Fin 1 → mxxMat1) × (Fin 1 → mxxMat1) × (Fin 1 → mxxMat1) × (Fin 8 → mxxMat1) × (Fin 8 → mxxMat1) × (Fin 8 → mxxMat1) × (Fin 8 → mxxMat1) × (Fin 8 → mxxMat1) × (Fin 8 → mxxMat1) × (Fin 8 → mxxMat1) × (Fin 8 → mxxMat1) × (Fin 16 → mxxMat1) × (Fin 16 → mxxMat1) × (Fin 16 → mxxMat1) × (Fin 16 → mxxMat1) × (Fin 2 → mxxMat7) × (Fin 2 → mxxMat1) × (Fin 2 → mxxMat1) × (Fin 32 → mxxMat1) × (Fin 32 → mxxMat1) × (Fin 32 → mxxMat1) × (Fin 32 → mxxMat1) × (Fin 8 → mxxMat1) × (Fin 8 → mxxMat1) × (Fin 8 → mxxMat1) × (Fin 8 → mxxMat1) × (Fin 16 → mxxMat1) × (Fin 16 → mxxMat1) × (Fin 16 → mxxMat1) × (Fin 16 → mxxMat1) × (Fin 16 → mxxMat1) × (Fin 16 → mxxMat1) × (Fin 16 → mxxMat1) × (Fin 16 → mxxMat1) × (Fin 16 → mxxMat1) × (Fin 16 → mxxMat1) × (Fin 16 → mxxMat1) × (Fin 16 → mxxMat1) × (Fin 16 → mxxMat1) × (Fin 16 → mxxMat1) × (Fin 16 → mxxMat1) × (Fin 16 → mxxMat1) × (Fin 14 → mxxMat1) × (Fin 14 → mxxMat1) × (Fin 14 → mxxMat1) × (Fin 14 → mxxMat1) × (Fin 16 → mxxMat1) × (Fin 16 → mxxMat1) × (Fin 16 → mxxMat1) × (Fin 16 → mxxMat1) × (Fin 540 → mxxMat7) × (Fin 4000 → mxxMat7) × (Fin 4000 → mxxMat7) × (Fin 500 → mxxMat7) × (Fin 500 → mxxMat7) × (Fin 500 → mxxMat7) × (Fin 500 → mxxMat7) × (Fin 2 → mxxMat1) × (Fin 2 → mxxMat1) × (Fin 32 → mxxMat1) × (Fin 32 → mxxMat1) × (Fin 32 → mxxMat1) × (Fin 32 → mxxMat1) × (Fin 35200 → mxxMat1) × (Fin 35200 → mxxMat1) × (Fin 35200 → mxxMat1) × (Fin 35200 → mxxMat1) × (Fin 176000 → mxxMat1) × (Fin 176000 → mxxMat1) × (Fin 176000 → mxxMat1) × (Fin 176000 → mxxMat1) × Unit

set_option genInjectivity false in
set_option genSizeOf false in
structure generatedRoot.Witness where
  w_0_0 : Fin 1 → mxxMat0
  w_0_1 : Fin 1 → MxxRuntime.TrapdoorValue (mxxMat0) Unit
  w_2_0 : Fin 2 → Fin 1600 → mxxMat1
  w_2_1 : Fin 2 → Fin 1600 → mxxMat1
  w_2_2 : Fin 2 → Fin 1600 → mxxMat1
  w_2_3 : Fin 2 → Fin 1600 → mxxMat1
  w_4_0 : Fin 3200 → mxxMat1
  w_6_0 : Fin 3200 → mxxMat1
  w_8_0 : Fin 3200 → mxxMat1
  w_10_0 : Fin 3200 → mxxMat1
  w_11_0 : Fin 2 → Fin 320 → mxxMat1
  w_11_1 : Fin 2 → Fin 320 → mxxMat1
  w_11_2 : Fin 2 → Fin 320 → mxxMat1
  w_11_3 : Fin 2 → Fin 320 → mxxMat1
  w_13_0 : Fin 640 → mxxMat1
  w_15_0 : Fin 640 → mxxMat1
  w_17_0 : Fin 640 → mxxMat1
  w_19_0 : Fin 640 → mxxMat1
  w_20_0 : Fin 2 → Fin 1 → mxxMat1
  w_20_1 : Fin 2 → Fin 1 → mxxMat1
  w_20_2 : Fin 2 → Fin 1 → mxxMat1
  w_20_3 : Fin 2 → Fin 1 → mxxMat1
  w_20_4 : Fin 2 → Fin 8 → mxxMat1
  w_20_5 : Fin 2 → Fin 8 → mxxMat1
  w_20_6 : Fin 2 → Fin 8 → mxxMat1
  w_20_7 : Fin 2 → Fin 8 → mxxMat1
  w_22_0 : Fin 2 → mxxMat1
  w_24_0 : Fin 2 → mxxMat1
  w_26_0 : Fin 2 → mxxMat1
  w_28_0 : Fin 2 → mxxMat1
  w_30_0 : Fin 16 → mxxMat1
  w_32_0 : Fin 16 → mxxMat1
  w_34_0 : Fin 16 → mxxMat1
  w_36_0 : Fin 16 → mxxMat1
  w_37_0 : mxxMat3
  w_38_0 : mxxMat3
  w_40_0 : Fin 1 → mxxMat1
  w_40_1 : Fin 1 → mxxMat1
  w_42_0 : Fin 1 → mxxMat1
  w_42_1 : Fin 1 → mxxMat1
  w_43_0 : Fin 1 → mxxMat6
  w_45_0 : Fin 1 → mxxMat1
  w_45_1 : Fin 1 → mxxMat1
  w_47_0 : Fin 1 → mxxMat1
  w_47_1 : Fin 1 → mxxMat1
  w_49_0 : Fin 8 → mxxMat1
  w_49_1 : Fin 8 → mxxMat1
  w_50_0 : Fin 8 → mxxMat1
  w_50_1 : Fin 8 → mxxMat1
  w_58_0 : Fin 2 → Fin 4 → mxxMat1
  w_58_1 : Fin 2 → Fin 4 → mxxMat1
  w_58_2 : Fin 2 → Fin 4 → mxxMat1
  w_58_3 : Fin 2 → Fin 4 → mxxMat1
  w_58_4 : Fin 2 → Fin 8 → mxxMat1
  w_58_5 : Fin 2 → Fin 8 → mxxMat1
  w_58_6 : Fin 2 → Fin 8 → mxxMat1
  w_58_7 : Fin 2 → Fin 8 → mxxMat1
  w_58_8 : Fin 2 → Fin 1 → mxxMat1
  w_58_9 : Fin 2 → Fin 1 → mxxMat1
  w_58_10 : Fin 2 → Fin 16 → mxxMat1
  w_58_11 : Fin 2 → Fin 16 → mxxMat1
  w_58_12 : Fin 2 → Fin 16 → mxxMat1
  w_58_13 : Fin 2 → Fin 16 → mxxMat1
  w_58_14 : Fin 2 → mxxMat7
  w_60_0 : Fin 8 → mxxMat1
  w_62_0 : Fin 8 → mxxMat1
  w_64_0 : Fin 8 → mxxMat1
  w_66_0 : Fin 8 → mxxMat1
  w_68_0 : Fin 16 → mxxMat1
  w_70_0 : Fin 16 → mxxMat1
  w_72_0 : Fin 16 → mxxMat1
  w_74_0 : Fin 16 → mxxMat1
  w_76_0 : Fin 2 → mxxMat1
  w_78_0 : Fin 2 → mxxMat1
  w_80_0 : Fin 32 → mxxMat1
  w_82_0 : Fin 32 → mxxMat1
  w_84_0 : Fin 32 → mxxMat1
  w_86_0 : Fin 32 → mxxMat1
  w_100_0 : Fin 2 → Fin 4 → mxxMat1
  w_100_1 : Fin 2 → Fin 4 → mxxMat1
  w_100_2 : Fin 2 → Fin 4 → mxxMat1
  w_100_3 : Fin 2 → Fin 4 → mxxMat1
  w_100_4 : Fin 2 → Fin 8 → mxxMat1
  w_100_5 : Fin 2 → Fin 8 → mxxMat1
  w_100_6 : Fin 2 → Fin 8 → mxxMat1
  w_100_7 : Fin 2 → Fin 8 → mxxMat1
  w_100_8 : Fin 2 → Fin 8 → mxxMat1
  w_100_9 : Fin 2 → Fin 8 → mxxMat1
  w_100_10 : Fin 2 → Fin 8 → mxxMat1
  w_100_11 : Fin 2 → Fin 8 → mxxMat1
  w_100_12 : Fin 2 → Fin 8 → mxxMat1
  w_100_13 : Fin 2 → Fin 8 → mxxMat1
  w_100_14 : Fin 2 → Fin 8 → mxxMat1
  w_100_15 : Fin 2 → Fin 8 → mxxMat1
  w_100_16 : Fin 2 → Fin 8 → mxxMat1
  w_100_17 : Fin 2 → Fin 8 → mxxMat1
  w_100_18 : Fin 2 → Fin 8 → mxxMat1
  w_100_19 : Fin 2 → Fin 8 → mxxMat1
  w_100_20 : Fin 2 → Fin 7 → mxxMat1
  w_100_21 : Fin 2 → Fin 7 → mxxMat1
  w_100_22 : Fin 2 → Fin 7 → mxxMat1
  w_100_23 : Fin 2 → Fin 7 → mxxMat1
  w_100_24 : Fin 2 → Fin 8 → mxxMat1
  w_100_25 : Fin 2 → Fin 8 → mxxMat1
  w_100_26 : Fin 2 → Fin 8 → mxxMat1
  w_100_27 : Fin 2 → Fin 8 → mxxMat1
  w_100_28 : Fin 2 → Fin 1 → mxxMat1
  w_100_29 : Fin 2 → Fin 1 → mxxMat1
  w_100_30 : Fin 2 → Fin 16 → mxxMat1
  w_100_31 : Fin 2 → Fin 16 → mxxMat1
  w_100_32 : Fin 2 → Fin 16 → mxxMat1
  w_100_33 : Fin 2 → Fin 16 → mxxMat1
  w_100_34 : Fin 2 → Fin 17600 → mxxMat1
  w_100_35 : Fin 2 → Fin 17600 → mxxMat1
  w_100_36 : Fin 2 → Fin 17600 → mxxMat1
  w_100_37 : Fin 2 → Fin 17600 → mxxMat1
  w_100_38 : Fin 2 → Fin 88000 → mxxMat1
  w_100_39 : Fin 2 → Fin 88000 → mxxMat1
  w_100_40 : Fin 2 → Fin 88000 → mxxMat1
  w_100_41 : Fin 2 → Fin 88000 → mxxMat1
  w_100_42 : Fin 2 → Fin 250 → mxxMat7
  w_100_43 : Fin 2 → Fin 250 → mxxMat7
  w_100_44 : Fin 2 → Fin 250 → mxxMat7
  w_100_45 : Fin 2 → Fin 250 → mxxMat7
  w_100_46 : Fin 2 → Fin 2000 → mxxMat7
  w_100_47 : Fin 2 → Fin 2000 → mxxMat7
  w_100_48 : Fin 2 → Fin 270 → mxxMat7
  w_102_0 : Fin 8 → mxxMat1
  w_104_0 : Fin 8 → mxxMat1
  w_106_0 : Fin 8 → mxxMat1
  w_108_0 : Fin 8 → mxxMat1
  w_110_0 : Fin 16 → mxxMat1
  w_112_0 : Fin 16 → mxxMat1
  w_114_0 : Fin 16 → mxxMat1
  w_116_0 : Fin 16 → mxxMat1
  w_118_0 : Fin 16 → mxxMat1
  w_120_0 : Fin 16 → mxxMat1
  w_122_0 : Fin 16 → mxxMat1
  w_124_0 : Fin 16 → mxxMat1
  w_126_0 : Fin 16 → mxxMat1
  w_128_0 : Fin 16 → mxxMat1
  w_130_0 : Fin 16 → mxxMat1
  w_132_0 : Fin 16 → mxxMat1
  w_134_0 : Fin 16 → mxxMat1
  w_136_0 : Fin 16 → mxxMat1
  w_138_0 : Fin 16 → mxxMat1
  w_140_0 : Fin 16 → mxxMat1
  w_142_0 : Fin 14 → mxxMat1
  w_144_0 : Fin 14 → mxxMat1
  w_146_0 : Fin 14 → mxxMat1
  w_148_0 : Fin 14 → mxxMat1
  w_150_0 : Fin 16 → mxxMat1
  w_152_0 : Fin 16 → mxxMat1
  w_154_0 : Fin 16 → mxxMat1
  w_156_0 : Fin 16 → mxxMat1
  w_158_0 : Fin 540 → mxxMat7
  w_160_0 : Fin 4000 → mxxMat7
  w_162_0 : Fin 4000 → mxxMat7
  w_164_0 : Fin 500 → mxxMat7
  w_166_0 : Fin 500 → mxxMat7
  w_168_0 : Fin 500 → mxxMat7
  w_170_0 : Fin 500 → mxxMat7
  w_172_0 : Fin 2 → mxxMat1
  w_174_0 : Fin 2 → mxxMat1
  w_176_0 : Fin 32 → mxxMat1
  w_178_0 : Fin 32 → mxxMat1
  w_180_0 : Fin 32 → mxxMat1
  w_182_0 : Fin 32 → mxxMat1
  w_184_0 : Fin 35200 → mxxMat1
  w_186_0 : Fin 35200 → mxxMat1
  w_188_0 : Fin 35200 → mxxMat1
  w_190_0 : Fin 35200 → mxxMat1
  w_192_0 : Fin 176000 → mxxMat1
  w_194_0 : Fin 176000 → mxxMat1
  w_196_0 : Fin 176000 → mxxMat1
  w_198_0 : Fin 176000 → mxxMat1

abbrev generatedRoot.constraints_5 (backend : MxxRuntime.BackendContext) (hashModel : MxxRuntime.HashModel) (params : Params) (w_0_0 : Fin 1 → mxxMat0) (w_4_0 : Fin 3200 → mxxMat1) (w_6_0 : Fin 3200 → mxxMat1) (w_8_0 : Fin 3200 → mxxMat1) (w_10_0 : Fin 3200 → mxxMat1) (w_13_0 : Fin 640 → mxxMat1) (w_15_0 : Fin 640 → mxxMat1) (w_17_0 : Fin 640 → mxxMat1) (w_19_0 : Fin 640 → mxxMat1) (w_22_0 : Fin 2 → mxxMat1) (w_24_0 : Fin 2 → mxxMat1) (w_26_0 : Fin 2 → mxxMat1) (w_28_0 : Fin 2 → mxxMat1) (w_30_0 : Fin 16 → mxxMat1) (w_32_0 : Fin 16 → mxxMat1) (w_34_0 : Fin 16 → mxxMat1) (w_36_0 : Fin 16 → mxxMat1) (w_40_0 : Fin 1 → mxxMat1) (w_40_1 : Fin 1 → mxxMat1) (w_42_0 : Fin 1 → mxxMat1) (w_42_1 : Fin 1 → mxxMat1) (w_43_0 : Fin 1 → mxxMat6) (w_45_0 : Fin 1 → mxxMat1) (w_45_1 : Fin 1 → mxxMat1) (w_47_0 : Fin 1 → mxxMat1) (w_47_1 : Fin 1 → mxxMat1) (w_49_0 : Fin 8 → mxxMat1) (w_49_1 : Fin 8 → mxxMat1) (w_50_0 : Fin 8 → mxxMat1) (w_50_1 : Fin 8 → mxxMat1) (w_58_14 : Fin 2 → mxxMat7) (w_60_0 : Fin 8 → mxxMat1) (w_62_0 : Fin 8 → mxxMat1) (w_64_0 : Fin 8 → mxxMat1) (w_66_0 : Fin 8 → mxxMat1) (w_68_0 : Fin 16 → mxxMat1) (w_70_0 : Fin 16 → mxxMat1) (w_72_0 : Fin 16 → mxxMat1) (w_74_0 : Fin 16 → mxxMat1) (w_76_0 : Fin 2 → mxxMat1) (w_78_0 : Fin 2 → mxxMat1) (w_80_0 : Fin 32 → mxxMat1) (w_82_0 : Fin 32 → mxxMat1) (w_84_0 : Fin 32 → mxxMat1) (w_86_0 : Fin 32 → mxxMat1) (w_100_29 : Fin 2 → Fin 1 → mxxMat1) (w_100_30 : Fin 2 → Fin 16 → mxxMat1) (w_100_31 : Fin 2 → Fin 16 → mxxMat1) (w_100_32 : Fin 2 → Fin 16 → mxxMat1) (w_100_33 : Fin 2 → Fin 16 → mxxMat1) (w_100_34 : Fin 2 → Fin 17600 → mxxMat1) (w_100_35 : Fin 2 → Fin 17600 → mxxMat1) (w_100_36 : Fin 2 → Fin 17600 → mxxMat1) (w_100_37 : Fin 2 → Fin 17600 → mxxMat1) (w_100_38 : Fin 2 → Fin 88000 → mxxMat1) (w_100_39 : Fin 2 → Fin 88000 → mxxMat1) (w_100_40 : Fin 2 → Fin 88000 → mxxMat1) (w_100_41 : Fin 2 → Fin 88000 → mxxMat1) (w_102_0 : Fin 8 → mxxMat1) (w_104_0 : Fin 8 → mxxMat1) (w_106_0 : Fin 8 → mxxMat1) (w_108_0 : Fin 8 → mxxMat1) (w_110_0 : Fin 16 → mxxMat1) (w_112_0 : Fin 16 → mxxMat1) (w_114_0 : Fin 16 → mxxMat1) (w_116_0 : Fin 16 → mxxMat1) (w_118_0 : Fin 16 → mxxMat1) (w_120_0 : Fin 16 → mxxMat1) (w_122_0 : Fin 16 → mxxMat1) (w_124_0 : Fin 16 → mxxMat1) (w_126_0 : Fin 16 → mxxMat1) (w_128_0 : Fin 16 → mxxMat1) (w_130_0 : Fin 16 → mxxMat1) (w_132_0 : Fin 16 → mxxMat1) (w_134_0 : Fin 16 → mxxMat1) (w_136_0 : Fin 16 → mxxMat1) (w_138_0 : Fin 16 → mxxMat1) (w_140_0 : Fin 16 → mxxMat1) (w_142_0 : Fin 14 → mxxMat1) (w_144_0 : Fin 14 → mxxMat1) (w_146_0 : Fin 14 → mxxMat1) (w_148_0 : Fin 14 → mxxMat1) (w_150_0 : Fin 16 → mxxMat1) (w_152_0 : Fin 16 → mxxMat1) (w_154_0 : Fin 16 → mxxMat1) (w_156_0 : Fin 16 → mxxMat1) (w_158_0 : Fin 540 → mxxMat7) (w_160_0 : Fin 4000 → mxxMat7) (w_162_0 : Fin 4000 → mxxMat7) (w_164_0 : Fin 500 → mxxMat7) (w_166_0 : Fin 500 → mxxMat7) (w_168_0 : Fin 500 → mxxMat7) (w_170_0 : Fin 500 → mxxMat7) (w_172_0 : Fin 2 → mxxMat1) (w_173_0 : Int) (w_174_0 : Fin 2 → mxxMat1) (w_175_0 : Int) (w_176_0 : Fin 32 → mxxMat1) (w_177_0 : Int) (w_178_0 : Fin 32 → mxxMat1) (w_179_0 : Int) (w_180_0 : Fin 32 → mxxMat1) (w_181_0 : Int) (w_182_0 : Fin 32 → mxxMat1) (w_183_0 : Int) (w_184_0 : Fin 35200 → mxxMat1) (w_185_0 : Int) (w_186_0 : Fin 35200 → mxxMat1) (w_187_0 : Int) (w_188_0 : Fin 35200 → mxxMat1) (w_189_0 : Int) (w_190_0 : Fin 35200 → mxxMat1) (w_191_0 : Int) (w_192_0 : Fin 176000 → mxxMat1) (w_193_0 : Int) (w_194_0 : Fin 176000 → mxxMat1) (w_195_0 : Int) (w_196_0 : Fin 176000 → mxxMat1) (w_197_0 : Int) (w_198_0 : Fin 176000 → mxxMat1) (outputs : (generatedRoot.OutputType)) : Prop :=
  (2) = 2 ∧
  (∀ i : Fin 2, parallel_generatedRoot_174 backend hashModel params i (w_100_29, (w_173_0, ())) (w_174_0 i)) ∧
  (32) = 32 ∧
  (∀ i : Fin 32, parallel_generatedRoot_176 backend hashModel params i (w_100_30, (w_175_0, ())) (w_176_0 i)) ∧
  (32) = 32 ∧
  (∀ i : Fin 32, parallel_generatedRoot_178 backend hashModel params i (w_100_31, (w_177_0, ())) (w_178_0 i)) ∧
  (32) = 32 ∧
  (∀ i : Fin 32, parallel_generatedRoot_180 backend hashModel params i (w_100_32, (w_179_0, ())) (w_180_0 i)) ∧
  (32) = 32 ∧
  (∀ i : Fin 32, parallel_generatedRoot_182 backend hashModel params i (w_100_33, (w_181_0, ())) (w_182_0 i)) ∧
  (35200) = 35200 ∧
  (∀ i : Fin 35200, parallel_generatedRoot_184 backend hashModel params i (w_100_34, (w_183_0, ())) (w_184_0 i)) ∧
  (35200) = 35200 ∧
  (∀ i : Fin 35200, parallel_generatedRoot_186 backend hashModel params i (w_100_35, (w_185_0, ())) (w_186_0 i)) ∧
  (35200) = 35200 ∧
  (∀ i : Fin 35200, parallel_generatedRoot_188 backend hashModel params i (w_100_36, (w_187_0, ())) (w_188_0 i)) ∧
  (35200) = 35200 ∧
  (∀ i : Fin 35200, parallel_generatedRoot_190 backend hashModel params i (w_100_37, (w_189_0, ())) (w_190_0 i)) ∧
  (176000) = 176000 ∧
  (∀ i : Fin 176000, parallel_generatedRoot_192 backend hashModel params i (w_100_38, (w_191_0, ())) (w_192_0 i)) ∧
  (176000) = 176000 ∧
  (∀ i : Fin 176000, parallel_generatedRoot_194 backend hashModel params i (w_100_39, (w_193_0, ())) (w_194_0 i)) ∧
  (176000) = 176000 ∧
  (∀ i : Fin 176000, parallel_generatedRoot_196 backend hashModel params i (w_100_40, (w_195_0, ())) (w_196_0 i)) ∧
  (176000) = 176000 ∧
  (∀ i : Fin 176000, parallel_generatedRoot_198 backend hashModel params i (w_100_41, (w_197_0, ())) (w_198_0 i)) ∧
  outputs = (w_0_0, (w_13_0, (w_15_0, (w_17_0, (w_19_0, (w_4_0, (w_6_0, (w_8_0, (w_10_0, (w_22_0, (w_24_0, (w_26_0, (w_28_0, (w_30_0, (w_32_0, (w_34_0, (w_36_0, (w_40_0, (w_40_1, (w_42_0, (w_42_1, (w_43_0, (w_45_0, (w_45_1, (w_47_0, (w_47_1, (w_49_0, (w_49_1, (w_50_0, (w_50_1, (w_60_0, (w_62_0, (w_64_0, (w_66_0, (w_68_0, (w_70_0, (w_72_0, (w_74_0, (w_58_14, (w_76_0, (w_78_0, (w_80_0, (w_82_0, (w_84_0, (w_86_0, (w_102_0, (w_104_0, (w_106_0, (w_108_0, (w_110_0, (w_112_0, (w_114_0, (w_116_0, (w_118_0, (w_120_0, (w_122_0, (w_124_0, (w_126_0, (w_128_0, (w_130_0, (w_132_0, (w_134_0, (w_136_0, (w_138_0, (w_140_0, (w_142_0, (w_144_0, (w_146_0, (w_148_0, (w_150_0, (w_152_0, (w_154_0, (w_156_0, (w_158_0, (w_160_0, (w_162_0, (w_164_0, (w_166_0, (w_168_0, (w_170_0, (w_172_0, (w_174_0, (w_176_0, (w_178_0, (w_180_0, (w_182_0, (w_184_0, (w_186_0, (w_188_0, (w_190_0, (w_192_0, (w_194_0, (w_196_0, (w_198_0, ()))))))))))))))))))))))))))))))))))))))))))))))))))))))))))))))))))))))))))))))))))))))))))))))

abbrev generatedRoot.constraints_4 (backend : MxxRuntime.BackendContext) (hashModel : MxxRuntime.HashModel) (params : Params) (w_100_20 : Fin 2 → Fin 7 → mxxMat1) (w_100_21 : Fin 2 → Fin 7 → mxxMat1) (w_100_22 : Fin 2 → Fin 7 → mxxMat1) (w_100_23 : Fin 2 → Fin 7 → mxxMat1) (w_100_24 : Fin 2 → Fin 8 → mxxMat1) (w_100_25 : Fin 2 → Fin 8 → mxxMat1) (w_100_26 : Fin 2 → Fin 8 → mxxMat1) (w_100_27 : Fin 2 → Fin 8 → mxxMat1) (w_100_28 : Fin 2 → Fin 1 → mxxMat1) (w_100_42 : Fin 2 → Fin 250 → mxxMat7) (w_100_43 : Fin 2 → Fin 250 → mxxMat7) (w_100_44 : Fin 2 → Fin 250 → mxxMat7) (w_100_45 : Fin 2 → Fin 250 → mxxMat7) (w_100_46 : Fin 2 → Fin 2000 → mxxMat7) (w_100_47 : Fin 2 → Fin 2000 → mxxMat7) (w_100_48 : Fin 2 → Fin 270 → mxxMat7) (w_141_0 : Int) (w_142_0 : Fin 14 → mxxMat1) (w_143_0 : Int) (w_144_0 : Fin 14 → mxxMat1) (w_145_0 : Int) (w_146_0 : Fin 14 → mxxMat1) (w_147_0 : Int) (w_148_0 : Fin 14 → mxxMat1) (w_149_0 : Int) (w_150_0 : Fin 16 → mxxMat1) (w_151_0 : Int) (w_152_0 : Fin 16 → mxxMat1) (w_153_0 : Int) (w_154_0 : Fin 16 → mxxMat1) (w_155_0 : Int) (w_156_0 : Fin 16 → mxxMat1) (w_157_0 : Int) (w_158_0 : Fin 540 → mxxMat7) (w_159_0 : Int) (w_160_0 : Fin 4000 → mxxMat7) (w_161_0 : Int) (w_162_0 : Fin 4000 → mxxMat7) (w_163_0 : Int) (w_164_0 : Fin 500 → mxxMat7) (w_165_0 : Int) (w_166_0 : Fin 500 → mxxMat7) (w_167_0 : Int) (w_168_0 : Fin 500 → mxxMat7) (w_169_0 : Int) (w_170_0 : Fin 500 → mxxMat7) (w_171_0 : Int) (w_172_0 : Fin 2 → mxxMat1) : Prop :=
  (14) = 14 ∧
  (∀ i : Fin 14, parallel_generatedRoot_142 backend hashModel params i (w_100_20, (w_141_0, ())) (w_142_0 i)) ∧
  (14) = 14 ∧
  (∀ i : Fin 14, parallel_generatedRoot_144 backend hashModel params i (w_100_21, (w_143_0, ())) (w_144_0 i)) ∧
  (14) = 14 ∧
  (∀ i : Fin 14, parallel_generatedRoot_146 backend hashModel params i (w_100_22, (w_145_0, ())) (w_146_0 i)) ∧
  (14) = 14 ∧
  (∀ i : Fin 14, parallel_generatedRoot_148 backend hashModel params i (w_100_23, (w_147_0, ())) (w_148_0 i)) ∧
  (16) = 16 ∧
  (∀ i : Fin 16, parallel_generatedRoot_150 backend hashModel params i (w_100_24, (w_149_0, ())) (w_150_0 i)) ∧
  (16) = 16 ∧
  (∀ i : Fin 16, parallel_generatedRoot_152 backend hashModel params i (w_100_25, (w_151_0, ())) (w_152_0 i)) ∧
  (16) = 16 ∧
  (∀ i : Fin 16, parallel_generatedRoot_154 backend hashModel params i (w_100_26, (w_153_0, ())) (w_154_0 i)) ∧
  (16) = 16 ∧
  (∀ i : Fin 16, parallel_generatedRoot_156 backend hashModel params i (w_100_27, (w_155_0, ())) (w_156_0 i)) ∧
  (540) = 540 ∧
  (∀ i : Fin 540, parallel_generatedRoot_158 backend hashModel params i (w_100_48, (w_157_0, ())) (w_158_0 i)) ∧
  (4000) = 4000 ∧
  (∀ i : Fin 4000, parallel_generatedRoot_160 backend hashModel params i (w_100_46, (w_159_0, ())) (w_160_0 i)) ∧
  (4000) = 4000 ∧
  (∀ i : Fin 4000, parallel_generatedRoot_162 backend hashModel params i (w_100_47, (w_161_0, ())) (w_162_0 i)) ∧
  (500) = 500 ∧
  (∀ i : Fin 500, parallel_generatedRoot_164 backend hashModel params i (w_100_45, (w_163_0, ())) (w_164_0 i)) ∧
  (500) = 500 ∧
  (∀ i : Fin 500, parallel_generatedRoot_166 backend hashModel params i (w_100_43, (w_165_0, ())) (w_166_0 i)) ∧
  (500) = 500 ∧
  (∀ i : Fin 500, parallel_generatedRoot_168 backend hashModel params i (w_100_42, (w_167_0, ())) (w_168_0 i)) ∧
  (500) = 500 ∧
  (∀ i : Fin 500, parallel_generatedRoot_170 backend hashModel params i (w_100_44, (w_169_0, ())) (w_170_0 i)) ∧
  (2) = 2 ∧
  (∀ i : Fin 2, parallel_generatedRoot_172 backend hashModel params i (w_100_28, (w_171_0, ())) (w_172_0 i))

abbrev generatedRoot.constraints_3 (backend : MxxRuntime.BackendContext) (hashModel : MxxRuntime.HashModel) (params : Params) (w_100_4 : Fin 2 → Fin 8 → mxxMat1) (w_100_5 : Fin 2 → Fin 8 → mxxMat1) (w_100_6 : Fin 2 → Fin 8 → mxxMat1) (w_100_7 : Fin 2 → Fin 8 → mxxMat1) (w_100_8 : Fin 2 → Fin 8 → mxxMat1) (w_100_9 : Fin 2 → Fin 8 → mxxMat1) (w_100_10 : Fin 2 → Fin 8 → mxxMat1) (w_100_11 : Fin 2 → Fin 8 → mxxMat1) (w_100_12 : Fin 2 → Fin 8 → mxxMat1) (w_100_13 : Fin 2 → Fin 8 → mxxMat1) (w_100_14 : Fin 2 → Fin 8 → mxxMat1) (w_100_15 : Fin 2 → Fin 8 → mxxMat1) (w_100_16 : Fin 2 → Fin 8 → mxxMat1) (w_100_17 : Fin 2 → Fin 8 → mxxMat1) (w_100_18 : Fin 2 → Fin 8 → mxxMat1) (w_100_19 : Fin 2 → Fin 8 → mxxMat1) (w_109_0 : Int) (w_110_0 : Fin 16 → mxxMat1) (w_111_0 : Int) (w_112_0 : Fin 16 → mxxMat1) (w_113_0 : Int) (w_114_0 : Fin 16 → mxxMat1) (w_115_0 : Int) (w_116_0 : Fin 16 → mxxMat1) (w_117_0 : Int) (w_118_0 : Fin 16 → mxxMat1) (w_119_0 : Int) (w_120_0 : Fin 16 → mxxMat1) (w_121_0 : Int) (w_122_0 : Fin 16 → mxxMat1) (w_123_0 : Int) (w_124_0 : Fin 16 → mxxMat1) (w_125_0 : Int) (w_126_0 : Fin 16 → mxxMat1) (w_127_0 : Int) (w_128_0 : Fin 16 → mxxMat1) (w_129_0 : Int) (w_130_0 : Fin 16 → mxxMat1) (w_131_0 : Int) (w_132_0 : Fin 16 → mxxMat1) (w_133_0 : Int) (w_134_0 : Fin 16 → mxxMat1) (w_135_0 : Int) (w_136_0 : Fin 16 → mxxMat1) (w_137_0 : Int) (w_138_0 : Fin 16 → mxxMat1) (w_139_0 : Int) (w_140_0 : Fin 16 → mxxMat1) : Prop :=
  (16) = 16 ∧
  (∀ i : Fin 16, parallel_generatedRoot_110 backend hashModel params i (w_100_4, (w_109_0, ())) (w_110_0 i)) ∧
  (16) = 16 ∧
  (∀ i : Fin 16, parallel_generatedRoot_112 backend hashModel params i (w_100_5, (w_111_0, ())) (w_112_0 i)) ∧
  (16) = 16 ∧
  (∀ i : Fin 16, parallel_generatedRoot_114 backend hashModel params i (w_100_6, (w_113_0, ())) (w_114_0 i)) ∧
  (16) = 16 ∧
  (∀ i : Fin 16, parallel_generatedRoot_116 backend hashModel params i (w_100_7, (w_115_0, ())) (w_116_0 i)) ∧
  (16) = 16 ∧
  (∀ i : Fin 16, parallel_generatedRoot_118 backend hashModel params i (w_100_8, (w_117_0, ())) (w_118_0 i)) ∧
  (16) = 16 ∧
  (∀ i : Fin 16, parallel_generatedRoot_120 backend hashModel params i (w_100_9, (w_119_0, ())) (w_120_0 i)) ∧
  (16) = 16 ∧
  (∀ i : Fin 16, parallel_generatedRoot_122 backend hashModel params i (w_100_10, (w_121_0, ())) (w_122_0 i)) ∧
  (16) = 16 ∧
  (∀ i : Fin 16, parallel_generatedRoot_124 backend hashModel params i (w_100_11, (w_123_0, ())) (w_124_0 i)) ∧
  (16) = 16 ∧
  (∀ i : Fin 16, parallel_generatedRoot_126 backend hashModel params i (w_100_12, (w_125_0, ())) (w_126_0 i)) ∧
  (16) = 16 ∧
  (∀ i : Fin 16, parallel_generatedRoot_128 backend hashModel params i (w_100_13, (w_127_0, ())) (w_128_0 i)) ∧
  (16) = 16 ∧
  (∀ i : Fin 16, parallel_generatedRoot_130 backend hashModel params i (w_100_14, (w_129_0, ())) (w_130_0 i)) ∧
  (16) = 16 ∧
  (∀ i : Fin 16, parallel_generatedRoot_132 backend hashModel params i (w_100_15, (w_131_0, ())) (w_132_0 i)) ∧
  (16) = 16 ∧
  (∀ i : Fin 16, parallel_generatedRoot_134 backend hashModel params i (w_100_16, (w_133_0, ())) (w_134_0 i)) ∧
  (16) = 16 ∧
  (∀ i : Fin 16, parallel_generatedRoot_136 backend hashModel params i (w_100_17, (w_135_0, ())) (w_136_0 i)) ∧
  (16) = 16 ∧
  (∀ i : Fin 16, parallel_generatedRoot_138 backend hashModel params i (w_100_18, (w_137_0, ())) (w_138_0 i)) ∧
  (16) = 16 ∧
  (∀ i : Fin 16, parallel_generatedRoot_140 backend hashModel params i (w_100_19, (w_139_0, ())) (w_140_0 i))

abbrev generatedRoot.constraints_2 (backend : MxxRuntime.BackendContext) (hashModel : MxxRuntime.HashModel) (params : Params) (w_1_0 : ByteArray) (w_52_0 : Fin 8 → Int) (w_53_0 : Fin 2 → Int) (w_87_0 : ByteArray) (w_88_0 : Fin 32 → Int) (w_89_0 : Fin 32 → Int) (w_90_0 : Fin 35200 → Int) (w_91_0 : Fin 35200 → Int) (w_92_0 : Fin 176000 → Int) (w_93_0 : Fin 176000 → Int) (w_94_0 : Fin 32 → Int) (w_95_0 : Fin 32 → Int) (w_96_0 : Fin 35200 → Int) (w_97_0 : Fin 35200 → Int) (w_98_0 : Fin 176000 → Int) (w_99_0 : Fin 176000 → Int) (w_0_0 : Fin 1 → mxxMat0) (w_0_1 : Fin 1 → MxxRuntime.TrapdoorValue (mxxMat0) Unit) (w_22_0 : Fin 2 → mxxMat1) (w_24_0 : Fin 2 → mxxMat1) (w_26_0 : Fin 2 → mxxMat1) (w_28_0 : Fin 2 → mxxMat1) (w_30_0 : Fin 16 → mxxMat1) (w_32_0 : Fin 16 → mxxMat1) (w_34_0 : Fin 16 → mxxMat1) (w_36_0 : Fin 16 → mxxMat1) (w_38_0 : mxxMat3) (w_58_3 : Fin 2 → Fin 4 → mxxMat1) (w_58_4 : Fin 2 → Fin 8 → mxxMat1) (w_58_5 : Fin 2 → Fin 8 → mxxMat1) (w_58_6 : Fin 2 → Fin 8 → mxxMat1) (w_58_7 : Fin 2 → Fin 8 → mxxMat1) (w_58_8 : Fin 2 → Fin 1 → mxxMat1) (w_58_9 : Fin 2 → Fin 1 → mxxMat1) (w_58_10 : Fin 2 → Fin 16 → mxxMat1) (w_58_11 : Fin 2 → Fin 16 → mxxMat1) (w_58_12 : Fin 2 → Fin 16 → mxxMat1) (w_58_13 : Fin 2 → Fin 16 → mxxMat1) (w_65_0 : Int) (w_66_0 : Fin 8 → mxxMat1) (w_67_0 : Int) (w_68_0 : Fin 16 → mxxMat1) (w_69_0 : Int) (w_70_0 : Fin 16 → mxxMat1) (w_71_0 : Int) (w_72_0 : Fin 16 → mxxMat1) (w_73_0 : Int) (w_74_0 : Fin 16 → mxxMat1) (w_75_0 : Int) (w_76_0 : Fin 2 → mxxMat1) (w_77_0 : Int) (w_78_0 : Fin 2 → mxxMat1) (w_79_0 : Int) (w_80_0 : Fin 32 → mxxMat1) (w_81_0 : Int) (w_82_0 : Fin 32 → mxxMat1) (w_83_0 : Int) (w_84_0 : Fin 32 → mxxMat1) (w_85_0 : Int) (w_86_0 : Fin 32 → mxxMat1) (w_100_0 : Fin 2 → Fin 4 → mxxMat1) (w_100_1 : Fin 2 → Fin 4 → mxxMat1) (w_100_2 : Fin 2 → Fin 4 → mxxMat1) (w_100_3 : Fin 2 → Fin 4 → mxxMat1) (w_100_4 : Fin 2 → Fin 8 → mxxMat1) (w_100_5 : Fin 2 → Fin 8 → mxxMat1) (w_100_6 : Fin 2 → Fin 8 → mxxMat1) (w_100_7 : Fin 2 → Fin 8 → mxxMat1) (w_100_8 : Fin 2 → Fin 8 → mxxMat1) (w_100_9 : Fin 2 → Fin 8 → mxxMat1) (w_100_10 : Fin 2 → Fin 8 → mxxMat1) (w_100_11 : Fin 2 → Fin 8 → mxxMat1) (w_100_12 : Fin 2 → Fin 8 → mxxMat1) (w_100_13 : Fin 2 → Fin 8 → mxxMat1) (w_100_14 : Fin 2 → Fin 8 → mxxMat1) (w_100_15 : Fin 2 → Fin 8 → mxxMat1) (w_100_16 : Fin 2 → Fin 8 → mxxMat1) (w_100_17 : Fin 2 → Fin 8 → mxxMat1) (w_100_18 : Fin 2 → Fin 8 → mxxMat1) (w_100_19 : Fin 2 → Fin 8 → mxxMat1) (w_100_20 : Fin 2 → Fin 7 → mxxMat1) (w_100_21 : Fin 2 → Fin 7 → mxxMat1) (w_100_22 : Fin 2 → Fin 7 → mxxMat1) (w_100_23 : Fin 2 → Fin 7 → mxxMat1) (w_100_24 : Fin 2 → Fin 8 → mxxMat1) (w_100_25 : Fin 2 → Fin 8 → mxxMat1) (w_100_26 : Fin 2 → Fin 8 → mxxMat1) (w_100_27 : Fin 2 → Fin 8 → mxxMat1) (w_100_28 : Fin 2 → Fin 1 → mxxMat1) (w_100_29 : Fin 2 → Fin 1 → mxxMat1) (w_100_30 : Fin 2 → Fin 16 → mxxMat1) (w_100_31 : Fin 2 → Fin 16 → mxxMat1) (w_100_32 : Fin 2 → Fin 16 → mxxMat1) (w_100_33 : Fin 2 → Fin 16 → mxxMat1) (w_100_34 : Fin 2 → Fin 17600 → mxxMat1) (w_100_35 : Fin 2 → Fin 17600 → mxxMat1) (w_100_36 : Fin 2 → Fin 17600 → mxxMat1) (w_100_37 : Fin 2 → Fin 17600 → mxxMat1) (w_100_38 : Fin 2 → Fin 88000 → mxxMat1) (w_100_39 : Fin 2 → Fin 88000 → mxxMat1) (w_100_40 : Fin 2 → Fin 88000 → mxxMat1) (w_100_41 : Fin 2 → Fin 88000 → mxxMat1) (w_100_42 : Fin 2 → Fin 250 → mxxMat7) (w_100_43 : Fin 2 → Fin 250 → mxxMat7) (w_100_44 : Fin 2 → Fin 250 → mxxMat7) (w_100_45 : Fin 2 → Fin 250 → mxxMat7) (w_100_46 : Fin 2 → Fin 2000 → mxxMat7) (w_100_47 : Fin 2 → Fin 2000 → mxxMat7) (w_100_48 : Fin 2 → Fin 270 → mxxMat7) (w_101_0 : Int) (w_102_0 : Fin 8 → mxxMat1) (w_103_0 : Int) (w_104_0 : Fin 8 → mxxMat1) (w_105_0 : Int) (w_106_0 : Fin 8 → mxxMat1) (w_107_0 : Int) (w_108_0 : Fin 8 → mxxMat1) : Prop :=
  (8) = 8 ∧
  (∀ i : Fin 8, parallel_generatedRoot_66 backend hashModel params i (w_58_3, (w_65_0, ())) (w_66_0 i)) ∧
  (16) = 16 ∧
  (∀ i : Fin 16, parallel_generatedRoot_68 backend hashModel params i (w_58_4, (w_67_0, ())) (w_68_0 i)) ∧
  (16) = 16 ∧
  (∀ i : Fin 16, parallel_generatedRoot_70 backend hashModel params i (w_58_5, (w_69_0, ())) (w_70_0 i)) ∧
  (16) = 16 ∧
  (∀ i : Fin 16, parallel_generatedRoot_72 backend hashModel params i (w_58_6, (w_71_0, ())) (w_72_0 i)) ∧
  (16) = 16 ∧
  (∀ i : Fin 16, parallel_generatedRoot_74 backend hashModel params i (w_58_7, (w_73_0, ())) (w_74_0 i)) ∧
  (2) = 2 ∧
  (∀ i : Fin 2, parallel_generatedRoot_76 backend hashModel params i (w_58_8, (w_75_0, ())) (w_76_0 i)) ∧
  (2) = 2 ∧
  (∀ i : Fin 2, parallel_generatedRoot_78 backend hashModel params i (w_58_9, (w_77_0, ())) (w_78_0 i)) ∧
  (32) = 32 ∧
  (∀ i : Fin 32, parallel_generatedRoot_80 backend hashModel params i (w_58_10, (w_79_0, ())) (w_80_0 i)) ∧
  (32) = 32 ∧
  (∀ i : Fin 32, parallel_generatedRoot_82 backend hashModel params i (w_58_11, (w_81_0, ())) (w_82_0 i)) ∧
  (32) = 32 ∧
  (∀ i : Fin 32, parallel_generatedRoot_84 backend hashModel params i (w_58_12, (w_83_0, ())) (w_84_0 i)) ∧
  (32) = 32 ∧
  (∀ i : Fin 32, parallel_generatedRoot_86 backend hashModel params i (w_58_13, (w_85_0, ())) (w_86_0 i)) ∧
  (2) = 2 ∧
  (∀ i : Fin 2, parallel_generatedRoot_100 backend hashModel params i (w_87_0, (w_38_0, (w_52_0, (w_53_0, (w_88_0, (w_89_0, (w_90_0, (w_91_0, (w_92_0, (w_93_0, (w_0_0, (w_0_1, (w_1_0, (w_94_0, (w_95_0, (w_1_0, (w_96_0, (w_97_0, (w_98_0, (w_99_0, (w_1_0, (w_1_0, (w_1_0, (w_22_0, (w_24_0, (w_26_0, (w_28_0, (w_1_0, (w_30_0, (w_32_0, (w_34_0, (w_36_0, (w_1_0, ()))))))))))))))))))))))))))))))))) ((w_100_0 i), ((w_100_1 i), ((w_100_2 i), ((w_100_3 i), ((w_100_4 i), ((w_100_5 i), ((w_100_6 i), ((w_100_7 i), ((w_100_8 i), ((w_100_9 i), ((w_100_10 i), ((w_100_11 i), ((w_100_12 i), ((w_100_13 i), ((w_100_14 i), ((w_100_15 i), ((w_100_16 i), ((w_100_17 i), ((w_100_18 i), ((w_100_19 i), ((w_100_20 i), ((w_100_21 i), ((w_100_22 i), ((w_100_23 i), ((w_100_24 i), ((w_100_25 i), ((w_100_26 i), ((w_100_27 i), ((w_100_28 i), ((w_100_29 i), ((w_100_30 i), ((w_100_31 i), ((w_100_32 i), ((w_100_33 i), ((w_100_34 i), ((w_100_35 i), ((w_100_36 i), ((w_100_37 i), ((w_100_38 i), ((w_100_39 i), ((w_100_40 i), ((w_100_41 i), ((w_100_42 i), ((w_100_43 i), ((w_100_44 i), ((w_100_45 i), ((w_100_46 i), ((w_100_47 i), ((w_100_48 i), ())))))))))))))))))))))))))))))))))))))))))))))))))) ∧
  (8) = 8 ∧
  (∀ i : Fin 8, parallel_generatedRoot_102 backend hashModel params i (w_100_0, (w_101_0, ())) (w_102_0 i)) ∧
  (8) = 8 ∧
  (∀ i : Fin 8, parallel_generatedRoot_104 backend hashModel params i (w_100_1, (w_103_0, ())) (w_104_0 i)) ∧
  (8) = 8 ∧
  (∀ i : Fin 8, parallel_generatedRoot_106 backend hashModel params i (w_100_2, (w_105_0, ())) (w_106_0 i)) ∧
  (8) = 8 ∧
  (∀ i : Fin 8, parallel_generatedRoot_108 backend hashModel params i (w_100_3, (w_107_0, ())) (w_108_0 i))

abbrev generatedRoot.constraints_1 (backend : MxxRuntime.BackendContext) (hashModel : MxxRuntime.HashModel) (params : Params) (w_1_0 : ByteArray) (w_44_0 : Int) (w_46_0 : Fin 1 → Int) (w_48_0 : Fin 8 → Int) (w_51_0 : ByteArray) (w_52_0 : Fin 8 → Int) (w_53_0 : Fin 2 → Int) (w_54_0 : Fin 32 → Int) (w_55_0 : Fin 32 → Int) (w_56_0 : Fin 32 → Int) (w_57_0 : Fin 32 → Int) (w_0_0 : Fin 1 → mxxMat0) (w_0_1 : Fin 1 → MxxRuntime.TrapdoorValue (mxxMat0) Unit) (w_20_4 : Fin 2 → Fin 8 → mxxMat1) (w_20_5 : Fin 2 → Fin 8 → mxxMat1) (w_20_6 : Fin 2 → Fin 8 → mxxMat1) (w_20_7 : Fin 2 → Fin 8 → mxxMat1) (w_29_0 : Int) (w_30_0 : Fin 16 → mxxMat1) (w_31_0 : Int) (w_32_0 : Fin 16 → mxxMat1) (w_33_0 : Int) (w_34_0 : Fin 16 → mxxMat1) (w_35_0 : Int) (w_36_0 : Fin 16 → mxxMat1) (w_37_0 : mxxMat3) (w_38_0 : mxxMat3) (w_39_0 : mxxMat3) (w_40_0 : Fin 1 → mxxMat1) (w_40_1 : Fin 1 → mxxMat1) (w_41_0 : mxxMat3) (w_42_0 : Fin 1 → mxxMat1) (w_42_1 : Fin 1 → mxxMat1) (w_43_0 : Fin 1 → mxxMat6) (w_45_0 : Fin 1 → mxxMat1) (w_45_1 : Fin 1 → mxxMat1) (w_47_0 : Fin 1 → mxxMat1) (w_47_1 : Fin 1 → mxxMat1) (w_49_0 : Fin 8 → mxxMat1) (w_49_1 : Fin 8 → mxxMat1) (w_50_0 : Fin 8 → mxxMat1) (w_50_1 : Fin 8 → mxxMat1) (w_58_0 : Fin 2 → Fin 4 → mxxMat1) (w_58_1 : Fin 2 → Fin 4 → mxxMat1) (w_58_2 : Fin 2 → Fin 4 → mxxMat1) (w_58_3 : Fin 2 → Fin 4 → mxxMat1) (w_58_4 : Fin 2 → Fin 8 → mxxMat1) (w_58_5 : Fin 2 → Fin 8 → mxxMat1) (w_58_6 : Fin 2 → Fin 8 → mxxMat1) (w_58_7 : Fin 2 → Fin 8 → mxxMat1) (w_58_8 : Fin 2 → Fin 1 → mxxMat1) (w_58_9 : Fin 2 → Fin 1 → mxxMat1) (w_58_10 : Fin 2 → Fin 16 → mxxMat1) (w_58_11 : Fin 2 → Fin 16 → mxxMat1) (w_58_12 : Fin 2 → Fin 16 → mxxMat1) (w_58_13 : Fin 2 → Fin 16 → mxxMat1) (w_58_14 : Fin 2 → mxxMat7) (w_59_0 : Int) (w_60_0 : Fin 8 → mxxMat1) (w_61_0 : Int) (w_62_0 : Fin 8 → mxxMat1) (w_63_0 : Int) (w_64_0 : Fin 8 → mxxMat1) : Prop :=
  (16) = 16 ∧
  (∀ i : Fin 16, parallel_generatedRoot_30 backend hashModel params i (w_20_4, (w_29_0, ())) (w_30_0 i)) ∧
  (16) = 16 ∧
  (∀ i : Fin 16, parallel_generatedRoot_32 backend hashModel params i (w_20_5, (w_31_0, ())) (w_32_0 i)) ∧
  (16) = 16 ∧
  (∀ i : Fin 16, parallel_generatedRoot_34 backend hashModel params i (w_20_6, (w_33_0, ())) (w_34_0 i)) ∧
  (16) = 16 ∧
  (∀ i : Fin 16, parallel_generatedRoot_36 backend hashModel params i (w_20_7, (w_35_0, ())) (w_36_0 i)) ∧
  MxxRuntime.uniformIntervalSample (0) (1) w_37_0 ∧
  MxxRuntime.uniformIntervalSample (-1) (1) w_38_0 ∧
  (1) = 1 ∧
  (∀ i : Fin 1, parallel_generatedRoot_40 backend hashModel params i (w_37_0, (w_1_0, (w_38_0, (w_39_0, ())))) ((w_40_0 i), ((w_40_1 i), ()))) ∧
  (1) = 1 ∧
  (∀ i : Fin 1, parallel_generatedRoot_42 backend hashModel params i (w_37_0, (w_1_0, (w_41_0, ()))) ((w_42_0 i), ((w_42_1 i), ()))) ∧
  (1) = 1 ∧
  (∀ i : Fin 1, parallel_generatedRoot_43 backend hashModel params i (w_37_0, (w_41_0, (w_0_0, ()))) (w_43_0 i)) ∧
  (1) = 1 ∧
  (∀ i : Fin 1, parallel_generatedRoot_45 backend hashModel params i (w_37_0, (w_1_0, (w_44_0, (w_38_0, ())))) ((w_45_0 i), ((w_45_1 i), ()))) ∧
  (1) = 1 ∧
  (∀ i : Fin 1, parallel_generatedRoot_47 backend hashModel params i (w_37_0, (w_1_0, ((w_46_0 i), ()))) ((w_47_0 i), ((w_47_1 i), ()))) ∧
  (8) = 8 ∧
  (∀ i : Fin 8, parallel_generatedRoot_49 backend hashModel params i (w_37_0, (w_1_0, ((w_48_0 i), ()))) ((w_49_0 i), ((w_49_1 i), ()))) ∧
  (8) = 8 ∧
  (∀ i : Fin 8, parallel_generatedRoot_50 backend hashModel params i (w_37_0, (w_1_0, ())) ((w_50_0 i), ((w_50_1 i), ()))) ∧
  (2) = 2 ∧
  (∀ i : Fin 2, parallel_generatedRoot_58 backend hashModel params i (w_51_0, (w_38_0, (w_52_0, (w_53_0, (w_54_0, (w_55_0, (w_0_0, (w_0_1, (w_1_0, (w_56_0, (w_57_0, ()))))))))))) ((w_58_0 i), ((w_58_1 i), ((w_58_2 i), ((w_58_3 i), ((w_58_4 i), ((w_58_5 i), ((w_58_6 i), ((w_58_7 i), ((w_58_8 i), ((w_58_9 i), ((w_58_10 i), ((w_58_11 i), ((w_58_12 i), ((w_58_13 i), ((w_58_14 i), ())))))))))))))))) ∧
  (8) = 8 ∧
  (∀ i : Fin 8, parallel_generatedRoot_60 backend hashModel params i (w_58_0, (w_59_0, ())) (w_60_0 i)) ∧
  (8) = 8 ∧
  (∀ i : Fin 8, parallel_generatedRoot_62 backend hashModel params i (w_58_1, (w_61_0, ())) (w_62_0 i)) ∧
  (8) = 8 ∧
  (∀ i : Fin 8, parallel_generatedRoot_64 backend hashModel params i (w_58_2, (w_63_0, ())) (w_64_0 i))

abbrev generatedRoot.constraints_0 (backend : MxxRuntime.BackendContext) (hashModel : MxxRuntime.HashModel) (params : Params) (w_1_0 : ByteArray) (w_0_0 : Fin 1 → mxxMat0) (w_0_1 : Fin 1 → MxxRuntime.TrapdoorValue (mxxMat0) Unit) (w_2_0 : Fin 2 → Fin 1600 → mxxMat1) (w_2_1 : Fin 2 → Fin 1600 → mxxMat1) (w_2_2 : Fin 2 → Fin 1600 → mxxMat1) (w_2_3 : Fin 2 → Fin 1600 → mxxMat1) (w_3_0 : Int) (w_4_0 : Fin 3200 → mxxMat1) (w_5_0 : Int) (w_6_0 : Fin 3200 → mxxMat1) (w_7_0 : Int) (w_8_0 : Fin 3200 → mxxMat1) (w_9_0 : Int) (w_10_0 : Fin 3200 → mxxMat1) (w_11_0 : Fin 2 → Fin 320 → mxxMat1) (w_11_1 : Fin 2 → Fin 320 → mxxMat1) (w_11_2 : Fin 2 → Fin 320 → mxxMat1) (w_11_3 : Fin 2 → Fin 320 → mxxMat1) (w_12_0 : Int) (w_13_0 : Fin 640 → mxxMat1) (w_14_0 : Int) (w_15_0 : Fin 640 → mxxMat1) (w_16_0 : Int) (w_17_0 : Fin 640 → mxxMat1) (w_18_0 : Int) (w_19_0 : Fin 640 → mxxMat1) (w_20_0 : Fin 2 → Fin 1 → mxxMat1) (w_20_1 : Fin 2 → Fin 1 → mxxMat1) (w_20_2 : Fin 2 → Fin 1 → mxxMat1) (w_20_3 : Fin 2 → Fin 1 → mxxMat1) (w_20_4 : Fin 2 → Fin 8 → mxxMat1) (w_20_5 : Fin 2 → Fin 8 → mxxMat1) (w_20_6 : Fin 2 → Fin 8 → mxxMat1) (w_20_7 : Fin 2 → Fin 8 → mxxMat1) (w_21_0 : Int) (w_22_0 : Fin 2 → mxxMat1) (w_23_0 : Int) (w_24_0 : Fin 2 → mxxMat1) (w_25_0 : Int) (w_26_0 : Fin 2 → mxxMat1) (w_27_0 : Int) (w_28_0 : Fin 2 → mxxMat1) : Prop :=
  (1) = 1 ∧
  (∀ i : Fin 1, parallel_generatedRoot_0 backend hashModel params i () ((w_0_0 i), ((w_0_1 i), ()))) ∧
  (2) = 2 ∧
  (∀ i : Fin 2, parallel_generatedRoot_2 backend hashModel params i w_1_0 ((w_2_0 i), ((w_2_1 i), ((w_2_2 i), ((w_2_3 i), ()))))) ∧
  (3200) = 3200 ∧
  (∀ i : Fin 3200, parallel_generatedRoot_4 backend hashModel params i (w_2_0, (w_3_0, ())) (w_4_0 i)) ∧
  (3200) = 3200 ∧
  (∀ i : Fin 3200, parallel_generatedRoot_6 backend hashModel params i (w_2_1, (w_5_0, ())) (w_6_0 i)) ∧
  (3200) = 3200 ∧
  (∀ i : Fin 3200, parallel_generatedRoot_8 backend hashModel params i (w_2_2, (w_7_0, ())) (w_8_0 i)) ∧
  (3200) = 3200 ∧
  (∀ i : Fin 3200, parallel_generatedRoot_10 backend hashModel params i (w_2_3, (w_9_0, ())) (w_10_0 i)) ∧
  (2) = 2 ∧
  (∀ i : Fin 2, parallel_generatedRoot_11 backend hashModel params i (w_4_0, (w_6_0, (w_8_0, (w_10_0, ())))) ((w_11_0 i), ((w_11_1 i), ((w_11_2 i), ((w_11_3 i), ()))))) ∧
  (640) = 640 ∧
  (∀ i : Fin 640, parallel_generatedRoot_13 backend hashModel params i (w_11_0, (w_12_0, ())) (w_13_0 i)) ∧
  (640) = 640 ∧
  (∀ i : Fin 640, parallel_generatedRoot_15 backend hashModel params i (w_11_1, (w_14_0, ())) (w_15_0 i)) ∧
  (640) = 640 ∧
  (∀ i : Fin 640, parallel_generatedRoot_17 backend hashModel params i (w_11_2, (w_16_0, ())) (w_17_0 i)) ∧
  (640) = 640 ∧
  (∀ i : Fin 640, parallel_generatedRoot_19 backend hashModel params i (w_11_3, (w_18_0, ())) (w_19_0 i)) ∧
  (2) = 2 ∧
  (∀ i : Fin 2, parallel_generatedRoot_20 backend hashModel params i (w_1_0, (w_4_0, (w_6_0, (w_8_0, (w_10_0, (w_13_0, (w_15_0, (w_17_0, (w_19_0, ()))))))))) ((w_20_0 i), ((w_20_1 i), ((w_20_2 i), ((w_20_3 i), ((w_20_4 i), ((w_20_5 i), ((w_20_6 i), ((w_20_7 i), ()))))))))) ∧
  (2) = 2 ∧
  (∀ i : Fin 2, parallel_generatedRoot_22 backend hashModel params i (w_20_0, (w_21_0, ())) (w_22_0 i)) ∧
  (2) = 2 ∧
  (∀ i : Fin 2, parallel_generatedRoot_24 backend hashModel params i (w_20_1, (w_23_0, ())) (w_24_0 i)) ∧
  (2) = 2 ∧
  (∀ i : Fin 2, parallel_generatedRoot_26 backend hashModel params i (w_20_2, (w_25_0, ())) (w_26_0 i)) ∧
  (2) = 2 ∧
  (∀ i : Fin 2, parallel_generatedRoot_28 backend hashModel params i (w_20_3, (w_27_0, ())) (w_28_0 i))

abbrev generatedRoot.body (backend : MxxRuntime.BackendContext) (hashModel : MxxRuntime.HashModel) (params : Params) (inputs : ByteArray × Int × (Fin 1 → Int) × (Fin 8 → Int) × ByteArray × (Fin 8 → Int) × (Fin 2 → Int) × (Fin 32 → Int) × (Fin 32 → Int) × (Fin 32 → Int) × (Fin 32 → Int) × ByteArray × (Fin 32 → Int) × (Fin 32 → Int) × (Fin 35200 → Int) × (Fin 35200 → Int) × (Fin 176000 → Int) × (Fin 176000 → Int) × (Fin 32 → Int) × (Fin 32 → Int) × (Fin 35200 → Int) × (Fin 35200 → Int) × (Fin 176000 → Int) × (Fin 176000 → Int) × Unit) (outputs : (generatedRoot.OutputType)) (witness : generatedRoot.Witness) : Prop :=
  let _params := params
  let _backend := backend
  let w_1_0 : ByteArray := inputs.1
  let w_44_0 : Int := inputs.2.1
  let w_46_0 : Fin 1 → Int := inputs.2.2.1
  let w_48_0 : Fin 8 → Int := inputs.2.2.2.1
  let w_51_0 : ByteArray := inputs.2.2.2.2.1
  let w_52_0 : Fin 8 → Int := inputs.2.2.2.2.2.1
  let w_53_0 : Fin 2 → Int := inputs.2.2.2.2.2.2.1
  let w_54_0 : Fin 32 → Int := inputs.2.2.2.2.2.2.2.1
  let w_55_0 : Fin 32 → Int := inputs.2.2.2.2.2.2.2.2.1
  let w_56_0 : Fin 32 → Int := inputs.2.2.2.2.2.2.2.2.2.1
  let w_57_0 : Fin 32 → Int := inputs.2.2.2.2.2.2.2.2.2.2.1
  let w_87_0 : ByteArray := inputs.2.2.2.2.2.2.2.2.2.2.2.1
  let w_88_0 : Fin 32 → Int := inputs.2.2.2.2.2.2.2.2.2.2.2.2.1
  let w_89_0 : Fin 32 → Int := inputs.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  let w_90_0 : Fin 35200 → Int := inputs.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  let w_91_0 : Fin 35200 → Int := inputs.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  let w_92_0 : Fin 176000 → Int := inputs.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  let w_93_0 : Fin 176000 → Int := inputs.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  let w_94_0 : Fin 32 → Int := inputs.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  let w_95_0 : Fin 32 → Int := inputs.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  let w_96_0 : Fin 35200 → Int := inputs.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  let w_97_0 : Fin 35200 → Int := inputs.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  let w_98_0 : Fin 176000 → Int := inputs.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  let w_99_0 : Fin 176000 → Int := inputs.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  let w_0_0 := witness.w_0_0
  let w_0_1 := witness.w_0_1
  let w_2_0 := witness.w_2_0
  let w_2_1 := witness.w_2_1
  let w_2_2 := witness.w_2_2
  let w_2_3 := witness.w_2_3
  let w_3_0 : Int := 1600
  let w_4_0 := witness.w_4_0
  let w_5_0 : Int := 1600
  let w_6_0 := witness.w_6_0
  let w_7_0 : Int := 1600
  let w_8_0 := witness.w_8_0
  let w_9_0 : Int := 1600
  let w_10_0 := witness.w_10_0
  let w_11_0 := witness.w_11_0
  let w_11_1 := witness.w_11_1
  let w_11_2 := witness.w_11_2
  let w_11_3 := witness.w_11_3
  let w_12_0 : Int := 320
  let w_13_0 := witness.w_13_0
  let w_14_0 : Int := 320
  let w_15_0 := witness.w_15_0
  let w_16_0 : Int := 320
  let w_17_0 := witness.w_17_0
  let w_18_0 : Int := 320
  let w_19_0 := witness.w_19_0
  let w_20_0 := witness.w_20_0
  let w_20_1 := witness.w_20_1
  let w_20_2 := witness.w_20_2
  let w_20_3 := witness.w_20_3
  let w_20_4 := witness.w_20_4
  let w_20_5 := witness.w_20_5
  let w_20_6 := witness.w_20_6
  let w_20_7 := witness.w_20_7
  let w_21_0 : Int := 1
  let w_22_0 := witness.w_22_0
  let w_23_0 : Int := 1
  let w_24_0 := witness.w_24_0
  let w_25_0 : Int := 1
  let w_26_0 := witness.w_26_0
  let w_27_0 : Int := 1
  let w_28_0 := witness.w_28_0
  let w_29_0 : Int := 8
  let w_30_0 := witness.w_30_0
  let w_31_0 : Int := 8
  let w_32_0 := witness.w_32_0
  let w_33_0 : Int := 8
  let w_34_0 := witness.w_34_0
  let w_35_0 : Int := 8
  let w_36_0 := witness.w_36_0
  let w_37_0 := witness.w_37_0
  let w_38_0 := witness.w_38_0
  let w_39_0 : mxxMat3 := (1 : mxxMat3)
  let w_40_0 := witness.w_40_0
  let w_40_1 := witness.w_40_1
  let w_41_0 : mxxMat3 := (1 : mxxMat3)
  let w_42_0 := witness.w_42_0
  let w_42_1 := witness.w_42_1
  let w_43_0 := witness.w_43_0
  let w_45_0 := witness.w_45_0
  let w_45_1 := witness.w_45_1
  let w_47_0 := witness.w_47_0
  let w_47_1 := witness.w_47_1
  let w_49_0 := witness.w_49_0
  let w_49_1 := witness.w_49_1
  let w_50_0 := witness.w_50_0
  let w_50_1 := witness.w_50_1
  let w_58_0 := witness.w_58_0
  let w_58_1 := witness.w_58_1
  let w_58_2 := witness.w_58_2
  let w_58_3 := witness.w_58_3
  let w_58_4 := witness.w_58_4
  let w_58_5 := witness.w_58_5
  let w_58_6 := witness.w_58_6
  let w_58_7 := witness.w_58_7
  let w_58_8 := witness.w_58_8
  let w_58_9 := witness.w_58_9
  let w_58_10 := witness.w_58_10
  let w_58_11 := witness.w_58_11
  let w_58_12 := witness.w_58_12
  let w_58_13 := witness.w_58_13
  let w_58_14 := witness.w_58_14
  let w_59_0 : Int := 4
  let w_60_0 := witness.w_60_0
  let w_61_0 : Int := 4
  let w_62_0 := witness.w_62_0
  let w_63_0 : Int := 4
  let w_64_0 := witness.w_64_0
  let w_65_0 : Int := 4
  let w_66_0 := witness.w_66_0
  let w_67_0 : Int := 8
  let w_68_0 := witness.w_68_0
  let w_69_0 : Int := 8
  let w_70_0 := witness.w_70_0
  let w_71_0 : Int := 8
  let w_72_0 := witness.w_72_0
  let w_73_0 : Int := 8
  let w_74_0 := witness.w_74_0
  let w_75_0 : Int := 1
  let w_76_0 := witness.w_76_0
  let w_77_0 : Int := 1
  let w_78_0 := witness.w_78_0
  let w_79_0 : Int := 16
  let w_80_0 := witness.w_80_0
  let w_81_0 : Int := 16
  let w_82_0 := witness.w_82_0
  let w_83_0 : Int := 16
  let w_84_0 := witness.w_84_0
  let w_85_0 : Int := 16
  let w_86_0 := witness.w_86_0
  let w_100_0 := witness.w_100_0
  let w_100_1 := witness.w_100_1
  let w_100_2 := witness.w_100_2
  let w_100_3 := witness.w_100_3
  let w_100_4 := witness.w_100_4
  let w_100_5 := witness.w_100_5
  let w_100_6 := witness.w_100_6
  let w_100_7 := witness.w_100_7
  let w_100_8 := witness.w_100_8
  let w_100_9 := witness.w_100_9
  let w_100_10 := witness.w_100_10
  let w_100_11 := witness.w_100_11
  let w_100_12 := witness.w_100_12
  let w_100_13 := witness.w_100_13
  let w_100_14 := witness.w_100_14
  let w_100_15 := witness.w_100_15
  let w_100_16 := witness.w_100_16
  let w_100_17 := witness.w_100_17
  let w_100_18 := witness.w_100_18
  let w_100_19 := witness.w_100_19
  let w_100_20 := witness.w_100_20
  let w_100_21 := witness.w_100_21
  let w_100_22 := witness.w_100_22
  let w_100_23 := witness.w_100_23
  let w_100_24 := witness.w_100_24
  let w_100_25 := witness.w_100_25
  let w_100_26 := witness.w_100_26
  let w_100_27 := witness.w_100_27
  let w_100_28 := witness.w_100_28
  let w_100_29 := witness.w_100_29
  let w_100_30 := witness.w_100_30
  let w_100_31 := witness.w_100_31
  let w_100_32 := witness.w_100_32
  let w_100_33 := witness.w_100_33
  let w_100_34 := witness.w_100_34
  let w_100_35 := witness.w_100_35
  let w_100_36 := witness.w_100_36
  let w_100_37 := witness.w_100_37
  let w_100_38 := witness.w_100_38
  let w_100_39 := witness.w_100_39
  let w_100_40 := witness.w_100_40
  let w_100_41 := witness.w_100_41
  let w_100_42 := witness.w_100_42
  let w_100_43 := witness.w_100_43
  let w_100_44 := witness.w_100_44
  let w_100_45 := witness.w_100_45
  let w_100_46 := witness.w_100_46
  let w_100_47 := witness.w_100_47
  let w_100_48 := witness.w_100_48
  let w_101_0 : Int := 4
  let w_102_0 := witness.w_102_0
  let w_103_0 : Int := 4
  let w_104_0 := witness.w_104_0
  let w_105_0 : Int := 4
  let w_106_0 := witness.w_106_0
  let w_107_0 : Int := 4
  let w_108_0 := witness.w_108_0
  let w_109_0 : Int := 8
  let w_110_0 := witness.w_110_0
  let w_111_0 : Int := 8
  let w_112_0 := witness.w_112_0
  let w_113_0 : Int := 8
  let w_114_0 := witness.w_114_0
  let w_115_0 : Int := 8
  let w_116_0 := witness.w_116_0
  let w_117_0 : Int := 8
  let w_118_0 := witness.w_118_0
  let w_119_0 : Int := 8
  let w_120_0 := witness.w_120_0
  let w_121_0 : Int := 8
  let w_122_0 := witness.w_122_0
  let w_123_0 : Int := 8
  let w_124_0 := witness.w_124_0
  let w_125_0 : Int := 8
  let w_126_0 := witness.w_126_0
  let w_127_0 : Int := 8
  let w_128_0 := witness.w_128_0
  let w_129_0 : Int := 8
  let w_130_0 := witness.w_130_0
  let w_131_0 : Int := 8
  let w_132_0 := witness.w_132_0
  let w_133_0 : Int := 8
  let w_134_0 := witness.w_134_0
  let w_135_0 : Int := 8
  let w_136_0 := witness.w_136_0
  let w_137_0 : Int := 8
  let w_138_0 := witness.w_138_0
  let w_139_0 : Int := 8
  let w_140_0 := witness.w_140_0
  let w_141_0 : Int := 7
  let w_142_0 := witness.w_142_0
  let w_143_0 : Int := 7
  let w_144_0 := witness.w_144_0
  let w_145_0 : Int := 7
  let w_146_0 := witness.w_146_0
  let w_147_0 : Int := 7
  let w_148_0 := witness.w_148_0
  let w_149_0 : Int := 8
  let w_150_0 := witness.w_150_0
  let w_151_0 : Int := 8
  let w_152_0 := witness.w_152_0
  let w_153_0 : Int := 8
  let w_154_0 := witness.w_154_0
  let w_155_0 : Int := 8
  let w_156_0 := witness.w_156_0
  let w_157_0 : Int := 270
  let w_158_0 := witness.w_158_0
  let w_159_0 : Int := 2000
  let w_160_0 := witness.w_160_0
  let w_161_0 : Int := 2000
  let w_162_0 := witness.w_162_0
  let w_163_0 : Int := 250
  let w_164_0 := witness.w_164_0
  let w_165_0 : Int := 250
  let w_166_0 := witness.w_166_0
  let w_167_0 : Int := 250
  let w_168_0 := witness.w_168_0
  let w_169_0 : Int := 250
  let w_170_0 := witness.w_170_0
  let w_171_0 : Int := 1
  let w_172_0 := witness.w_172_0
  let w_173_0 : Int := 1
  let w_174_0 := witness.w_174_0
  let w_175_0 : Int := 16
  let w_176_0 := witness.w_176_0
  let w_177_0 : Int := 16
  let w_178_0 := witness.w_178_0
  let w_179_0 : Int := 16
  let w_180_0 := witness.w_180_0
  let w_181_0 : Int := 16
  let w_182_0 := witness.w_182_0
  let w_183_0 : Int := 17600
  let w_184_0 := witness.w_184_0
  let w_185_0 : Int := 17600
  let w_186_0 := witness.w_186_0
  let w_187_0 : Int := 17600
  let w_188_0 := witness.w_188_0
  let w_189_0 : Int := 17600
  let w_190_0 := witness.w_190_0
  let w_191_0 : Int := 88000
  let w_192_0 := witness.w_192_0
  let w_193_0 : Int := 88000
  let w_194_0 := witness.w_194_0
  let w_195_0 : Int := 88000
  let w_196_0 := witness.w_196_0
  let w_197_0 : Int := 88000
  let w_198_0 := witness.w_198_0
  generatedRoot.constraints_0 backend hashModel params w_1_0 w_0_0 w_0_1 w_2_0 w_2_1 w_2_2 w_2_3 w_3_0 w_4_0 w_5_0 w_6_0 w_7_0 w_8_0 w_9_0 w_10_0 w_11_0 w_11_1 w_11_2 w_11_3 w_12_0 w_13_0 w_14_0 w_15_0 w_16_0 w_17_0 w_18_0 w_19_0 w_20_0 w_20_1 w_20_2 w_20_3 w_20_4 w_20_5 w_20_6 w_20_7 w_21_0 w_22_0 w_23_0 w_24_0 w_25_0 w_26_0 w_27_0 w_28_0 ∧
    generatedRoot.constraints_1 backend hashModel params w_1_0 w_44_0 w_46_0 w_48_0 w_51_0 w_52_0 w_53_0 w_54_0 w_55_0 w_56_0 w_57_0 w_0_0 w_0_1 w_20_4 w_20_5 w_20_6 w_20_7 w_29_0 w_30_0 w_31_0 w_32_0 w_33_0 w_34_0 w_35_0 w_36_0 w_37_0 w_38_0 w_39_0 w_40_0 w_40_1 w_41_0 w_42_0 w_42_1 w_43_0 w_45_0 w_45_1 w_47_0 w_47_1 w_49_0 w_49_1 w_50_0 w_50_1 w_58_0 w_58_1 w_58_2 w_58_3 w_58_4 w_58_5 w_58_6 w_58_7 w_58_8 w_58_9 w_58_10 w_58_11 w_58_12 w_58_13 w_58_14 w_59_0 w_60_0 w_61_0 w_62_0 w_63_0 w_64_0 ∧
    generatedRoot.constraints_2 backend hashModel params w_1_0 w_52_0 w_53_0 w_87_0 w_88_0 w_89_0 w_90_0 w_91_0 w_92_0 w_93_0 w_94_0 w_95_0 w_96_0 w_97_0 w_98_0 w_99_0 w_0_0 w_0_1 w_22_0 w_24_0 w_26_0 w_28_0 w_30_0 w_32_0 w_34_0 w_36_0 w_38_0 w_58_3 w_58_4 w_58_5 w_58_6 w_58_7 w_58_8 w_58_9 w_58_10 w_58_11 w_58_12 w_58_13 w_65_0 w_66_0 w_67_0 w_68_0 w_69_0 w_70_0 w_71_0 w_72_0 w_73_0 w_74_0 w_75_0 w_76_0 w_77_0 w_78_0 w_79_0 w_80_0 w_81_0 w_82_0 w_83_0 w_84_0 w_85_0 w_86_0 w_100_0 w_100_1 w_100_2 w_100_3 w_100_4 w_100_5 w_100_6 w_100_7 w_100_8 w_100_9 w_100_10 w_100_11 w_100_12 w_100_13 w_100_14 w_100_15 w_100_16 w_100_17 w_100_18 w_100_19 w_100_20 w_100_21 w_100_22 w_100_23 w_100_24 w_100_25 w_100_26 w_100_27 w_100_28 w_100_29 w_100_30 w_100_31 w_100_32 w_100_33 w_100_34 w_100_35 w_100_36 w_100_37 w_100_38 w_100_39 w_100_40 w_100_41 w_100_42 w_100_43 w_100_44 w_100_45 w_100_46 w_100_47 w_100_48 w_101_0 w_102_0 w_103_0 w_104_0 w_105_0 w_106_0 w_107_0 w_108_0 ∧
    generatedRoot.constraints_3 backend hashModel params w_100_4 w_100_5 w_100_6 w_100_7 w_100_8 w_100_9 w_100_10 w_100_11 w_100_12 w_100_13 w_100_14 w_100_15 w_100_16 w_100_17 w_100_18 w_100_19 w_109_0 w_110_0 w_111_0 w_112_0 w_113_0 w_114_0 w_115_0 w_116_0 w_117_0 w_118_0 w_119_0 w_120_0 w_121_0 w_122_0 w_123_0 w_124_0 w_125_0 w_126_0 w_127_0 w_128_0 w_129_0 w_130_0 w_131_0 w_132_0 w_133_0 w_134_0 w_135_0 w_136_0 w_137_0 w_138_0 w_139_0 w_140_0 ∧
    generatedRoot.constraints_4 backend hashModel params w_100_20 w_100_21 w_100_22 w_100_23 w_100_24 w_100_25 w_100_26 w_100_27 w_100_28 w_100_42 w_100_43 w_100_44 w_100_45 w_100_46 w_100_47 w_100_48 w_141_0 w_142_0 w_143_0 w_144_0 w_145_0 w_146_0 w_147_0 w_148_0 w_149_0 w_150_0 w_151_0 w_152_0 w_153_0 w_154_0 w_155_0 w_156_0 w_157_0 w_158_0 w_159_0 w_160_0 w_161_0 w_162_0 w_163_0 w_164_0 w_165_0 w_166_0 w_167_0 w_168_0 w_169_0 w_170_0 w_171_0 w_172_0 ∧
    generatedRoot.constraints_5 backend hashModel params w_0_0 w_4_0 w_6_0 w_8_0 w_10_0 w_13_0 w_15_0 w_17_0 w_19_0 w_22_0 w_24_0 w_26_0 w_28_0 w_30_0 w_32_0 w_34_0 w_36_0 w_40_0 w_40_1 w_42_0 w_42_1 w_43_0 w_45_0 w_45_1 w_47_0 w_47_1 w_49_0 w_49_1 w_50_0 w_50_1 w_58_14 w_60_0 w_62_0 w_64_0 w_66_0 w_68_0 w_70_0 w_72_0 w_74_0 w_76_0 w_78_0 w_80_0 w_82_0 w_84_0 w_86_0 w_100_29 w_100_30 w_100_31 w_100_32 w_100_33 w_100_34 w_100_35 w_100_36 w_100_37 w_100_38 w_100_39 w_100_40 w_100_41 w_102_0 w_104_0 w_106_0 w_108_0 w_110_0 w_112_0 w_114_0 w_116_0 w_118_0 w_120_0 w_122_0 w_124_0 w_126_0 w_128_0 w_130_0 w_132_0 w_134_0 w_136_0 w_138_0 w_140_0 w_142_0 w_144_0 w_146_0 w_148_0 w_150_0 w_152_0 w_154_0 w_156_0 w_158_0 w_160_0 w_162_0 w_164_0 w_166_0 w_168_0 w_170_0 w_172_0 w_173_0 w_174_0 w_175_0 w_176_0 w_177_0 w_178_0 w_179_0 w_180_0 w_181_0 w_182_0 w_183_0 w_184_0 w_185_0 w_186_0 w_187_0 w_188_0 w_189_0 w_190_0 w_191_0 w_192_0 w_193_0 w_194_0 w_195_0 w_196_0 w_197_0 w_198_0 outputs

def generatedRoot (backend : MxxRuntime.BackendContext) (hashModel : MxxRuntime.HashModel) (params : Params) (inputs : ByteArray × Int × (Fin 1 → Int) × (Fin 8 → Int) × ByteArray × (Fin 8 → Int) × (Fin 2 → Int) × (Fin 32 → Int) × (Fin 32 → Int) × (Fin 32 → Int) × (Fin 32 → Int) × ByteArray × (Fin 32 → Int) × (Fin 32 → Int) × (Fin 35200 → Int) × (Fin 35200 → Int) × (Fin 176000 → Int) × (Fin 176000 → Int) × (Fin 32 → Int) × (Fin 32 → Int) × (Fin 35200 → Int) × (Fin 35200 → Int) × (Fin 176000 → Int) × (Fin 176000 → Int) × Unit) (outputs : (generatedRoot.OutputType)) : Prop :=
  ∃ witness : generatedRoot.Witness,
    generatedRoot.body backend hashModel params inputs outputs witness


end Stage_obfuscate
