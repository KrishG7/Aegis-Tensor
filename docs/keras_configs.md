# Keras Config False-Positive Check (K15)

Generated: `2026-12-22T17:40:39Z` · Detection fingerprint: `adc5ad63d47ab69e`

Checked **101** `.keras` files across up to **60** popular Hugging Face `keras` repositories over HTTP range requests (no weights downloaded). Flagged: **40**.

| Repo | File | Findings |
|---|---|---|
| `dquin/mhcaf-net-v2` | `outputs_paper_matched_s42/optuna_backbone_40x/active/best.keras` | none |
| `dquin/mhcaf-net-v2` | `outputs_paper_matched_s42/optuna_backbone_40x/active/resume.keras` | none |
| `CaxtonEmeraldS/CholesterolConcentrationPredictor` | `celu/seed_1/model_1.keras` | none |
| `CaxtonEmeraldS/CholesterolConcentrationPredictor` | `celu/seed_1/model_10.keras` | none |
| `Aryant050/Stock_Market` | `branch-a/360ONE/360ONE_15m.best.keras` | keras_custom_object (SUSPICIOUS), keras_custom_object (SUSPICIOUS), keras_custom_object (SUSPICIOUS), keras_custom_object (SUSPICIOUS), keras_custom_object (SUSPICIOUS), keras_custom_object (SUSPICIOUS), keras_custom_object (SUSPICIOUS), keras_custom_object (SUSPICIOUS), keras_custom_object (SUSPICIOUS), keras_custom_object (SUSPICIOUS), keras_custom_object (SUSPICIOUS), keras_custom_object (SUSPICIOUS), keras_custom_object (SUSPICIOUS), keras_custom_object (SUSPICIOUS), keras_custom_object (SUSPICIOUS), keras_custom_object (SUSPICIOUS), keras_custom_object (SUSPICIOUS) |
| `Aryant050/Stock_Market` | `branch-a/360ONE/360ONE_3m.best.keras` | keras_custom_object (SUSPICIOUS), keras_custom_object (SUSPICIOUS), keras_custom_object (SUSPICIOUS), keras_custom_object (SUSPICIOUS), keras_custom_object (SUSPICIOUS), keras_custom_object (SUSPICIOUS), keras_custom_object (SUSPICIOUS), keras_custom_object (SUSPICIOUS), keras_custom_object (SUSPICIOUS), keras_custom_object (SUSPICIOUS), keras_custom_object (SUSPICIOUS), keras_custom_object (SUSPICIOUS), keras_custom_object (SUSPICIOUS), keras_custom_object (SUSPICIOUS), keras_custom_object (SUSPICIOUS), keras_custom_object (SUSPICIOUS), keras_custom_object (SUSPICIOUS) |
| `Steenslid/ecg-ptbxl-classification` | `ecg_cnn_final.keras` | keras_custom_object (SUSPICIOUS) |
| `Steenslid/ecg-ptbxl-classification` | `ecg_model.keras` | none |
| `ScanMe/test-models` | `eval_lambda.keras` | keras_lambda (SUSPICIOUS) |
| `joshuandwilliams/AutoCDAScorer_Models` | `models/01_Base_CNN_RandomSearch/01_Categorical_Loss/results/0.611193_1317/model.keras` | none |
| `joshuandwilliams/AutoCDAScorer_Models` | `models/01_Base_CNN_RandomSearch/01_Categorical_Loss/results/0.611196_1443/model.keras` | none |
| `StockCast/seperate` | `models/00DS30/lstm_00DS30_seq60_nahead1.keras` | none |
| `StockCast/seperate` | `models/00DS30/lstm_00DS30_seq60_nahead15.keras` | none |
| `tanjina284/puma_model` | `attention_nuclei_epoch100_datasetsize65616_fullmodel.keras` | keras_custom_object (SUSPICIOUS) |
| `tanjina284/puma_model` | `attention_nuclei_epoch105_datasetsize65616_fullmodel.keras` | keras_custom_object (SUSPICIOUS) |
| `DaneshSelwal/Classification-Uncertainty-Quantification` | `examples/372_band_uncertainty_quantification/results/models/AlexNet_CNN_MultiHead_best.keras` | none |
| `DaneshSelwal/Classification-Uncertainty-Quantification` | `examples/372_band_uncertainty_quantification/results/models/AlexNet_CNN_MultiHead_final.keras` | none |
| `klcn-phishing-lab/klcn16-phishing-lstm` | `checkpoints/baseline_lstm_word2vec_best.keras` | none |
| `klcn-phishing-lab/klcn16-phishing-lstm` | `checkpoints/baseline_lstm_word2vec_last.keras` | none |
| `AaraSR/pfz-research` | `convlstm_refiner/convlstm_refiner.keras` | keras_custom_object (SUSPICIOUS) |
| `AaraSR/pfz-research` | `convlstm_refiner_v2/convlstm_refiner_v2.keras` | keras_custom_object (SUSPICIOUS) |
| `tawsif18/puma_model_checkpoints` | `attention_tissue_epoch10_datasetsize16000_fullmodel.keras` | keras_custom_object (SUSPICIOUS) |
| `tawsif18/puma_model_checkpoints` | `attention_tissue_epoch15_datasetsize16000_fullmodel.keras` | keras_custom_object (SUSPICIOUS) |
| `giorgettino/Specialist-ai` | `modello_ep_01.keras` | none |
| `giorgettino/Specialist-ai` | `modello_ep_02.keras` | none |
| `StockCast/gru` | `models/00DS30/gru_00DS30_seq60_nahead1.keras` | none |
| `StockCast/gru` | `models/00DS30/gru_00DS30_seq60_nahead15.keras` | none |
| `Ananthusajeev190/Venomoussaversai` | `keraool.keras` | none |
| `Ananthusajeev190/Venomoussaversai` | `model.keras` | none |
| `Jdbbd/Universal-Model-V29-Full` | `xd_universal.keras` | keras_custom_object (SUSPICIOUS) |
| `Jeremy341/MIRA-AI` | `models/classifier/mira_classifier_baseline.keras` | none |
| `Jeremy341/MIRA-AI` | `models/classifier/mira_classifier_transfer.keras` | none |
| `Genereux-akotenou/genomics-tf-prediction` | `Binary-Classifier/AP2/FEEDFORWARD_k2.keras` | none |
| `Genereux-akotenou/genomics-tf-prediction` | `Binary-Classifier/AP2/FEEDFORWARD_k3.keras` | none |
| `Datadragon110/freshwater-salmon-analysis-step7` | `models/p3_mnv2_a0.5_160_g0.keras` | none |
| `Datadragon110/freshwater-salmon-analysis-step7` | `models/p3_mnv2_a0.5_160_g1.keras` | none |
| `Neural-Network-Project/ECG-Disease-Classifier` | `archive/final_model.keras` | keras_lambda (SUSPICIOUS) |
| `Neural-Network-Project/ECG-Disease-Classifier` | `checkpoints/checkpoint_epoch_1.keras` | none |
| `joshuandwilliams/AutoCDAScorer` | `geom_cnn_2473.keras` | none |
| `joshuandwilliams/AutoCDAScorer` | `geom_cnn_3549.keras` | none |
| `inviolus/VoxHOD` | `voxhod.keras` | keras_custom_object (SUSPICIOUS) |
| `inviolus/VoxHOD` | `voxhod_nano.keras` | keras_custom_object (SUSPICIOUS) |
| `mhdank/puma_model_checkpoints` | `attention_tissue_epoch10_datasetsize16000_fullmodel.keras` | keras_custom_object (SUSPICIOUS) |
| `mhdank/puma_model_checkpoints` | `attention_tissue_epoch15_datasetsize16000_fullmodel.keras` | keras_custom_object (SUSPICIOUS) |
| `hugocornellier/cat-face-landmarks` | `keras/landmarks_mobilenetv3l_384.keras` | keras_custom_object (SUSPICIOUS), keras_custom_object (SUSPICIOUS), keras_custom_object (SUSPICIOUS) |
| `hugocornellier/cat-face-landmarks` | `keras/localizer_224.keras` | keras_custom_object (SUSPICIOUS) |
| `DhruvKatharotiya/smart-agriculture-models` | `disease/apple_resnet50_finetuned.keras` | keras_lambda (SUSPICIOUS) |
| `DhruvKatharotiya/smart-agriculture-models` | `disease/black_gram_leaf_resnet50_finetuned.keras` | keras_lambda (SUSPICIOUS) |
| `alejandroramirezucb/glycine-vision-models` | `model1_binary.keras` | none |
| `alejandroramirezucb/glycine-vision-models` | `model2_pathogen.keras` | none |
| `hellothisisaswin/ecg-ptbxl-classification` | `ecg_cnn_final.keras` | keras_custom_object (SUSPICIOUS) |
| `hellothisisaswin/ecg-ptbxl-classification` | `ecg_model.keras` | none |
| `Blagoja/ecg-ptbxl-classification` | `ecg_cnn_final.keras` | keras_custom_object (SUSPICIOUS) |
| `Blagoja/ecg-ptbxl-classification` | `ecg_model.keras` | none |
| `sdmlai/plantdoc-predictor` | `models/convnext_base_v1_plant_disease/convnext_base_v1_plant_disease_model.keras` | none |
| `sdmlai/plantdoc-predictor` | `models/convnext_small_v1_plant_disease/convnext_small_v1_plant_disease_model.keras` | none |
| `hugocornellier/dog-face-landmarks` | `keras/landmarks_mobilenetv3l_384.keras` | keras_custom_object (SUSPICIOUS), keras_custom_object (SUSPICIOUS), keras_custom_object (SUSPICIOUS) |
| `hugocornellier/dog-face-landmarks` | `keras/localizer_224.keras` | keras_custom_object (SUSPICIOUS) |
| `Datadragon110/freshwater-salmon-analysis-step3` | `models/effnetb0_g0.keras` | none |
| `Datadragon110/freshwater-salmon-analysis-step3` | `models/mnv3small_g0.keras` | none |
| `Podtyazhki1337/3d-neurons-segmentation` | `unet3d/unet3d_human_neurons_dodt_light_aug/final.keras` | keras_custom_object (SUSPICIOUS) |
| `Podtyazhki1337/3d-neurons-segmentation` | `unet3d/unet3d_human_neurons_dodt_no_aug/final.keras` | keras_custom_object (SUSPICIOUS) |
| `eschatialabs/xdfdet` | `aug-cutout-black.keras` | none |
| `eschatialabs/xdfdet` | `aug-cutout-random.keras` | none |
| `inviolus/DictarisASR` | `erdem_asr.keras` | none |
| `inviolus/DictarisASR` | `erdem_asr_conv1d_c96.keras` | none |
| `JabaleNurAdnan/CS_Checkpoints_Dataset` | `CICIDS2017__BiLSTM__FedAvg__iid/model.keras` | none |
| `JabaleNurAdnan/CS_Checkpoints_Dataset` | `CICIDS2017__BiLSTM__FedAvg__non_iid/model.keras` | none |
| `pollen-robotics/wake-word-detector` | `wake_word_detector.keras` | none |
| `pollen-robotics/wake-word-detector` | `wake_word_touch_detector.keras` | none |
| `Datadragon110/freshwater-quantization-models` | `models/effnetb0_g0.keras` | none |
| `Datadragon110/freshwater-quantization-models` | `models/effnetb0_g1.keras` | none |
| `Datadragon110/freshwater-salmon-analysis-step5` | `models/p3_effb0_a1_224_ft_g0.keras` | none |
| `Datadragon110/freshwater-salmon-analysis-step5` | `models/p3_effb0_a1_224_ft_g1.keras` | none |
| `adineo/cumulonimbus-cloud-classifier` | `models/cloud_model.keras` | none |
| `adineo/cumulonimbus-cloud-classifier` | `models/ensemble/member_0.keras` | none |
| `hzhongresearch/yamnetp_ahead_ds` | `yamnetp_ahead_ds_24dB.keras` | keras_external_load (SUSPICIOUS) |
| `hzhongresearch/yamnetp_ahead_ds` | `yamnetp_ahead_ds_agc.keras` | keras_external_load (SUSPICIOUS) |
| `milatham/SPINDLE` | `models/1000/model_0.keras` | keras_custom_object (SUSPICIOUS) |
| `milatham/SPINDLE` | `models/1000/model_1.keras` | keras_custom_object (SUSPICIOUS) |
| `shkelqim2026/EfficientNet` | `EfficientNet-B2/Models/best_efficientnet_stage1.keras` | keras_lambda (SUSPICIOUS) |
| `shkelqim2026/EfficientNet` | `EfficientNet-B2/Models/best_efficientnet_stage2.keras` | none |
| `Chizzsam/vton-checkpoints` | `chizzsam_vton_5star_colorfix_final.keras` | none |
| `Chizzsam/vton-checkpoints` | `model_epoch_10.keras` | none |
| `TEiXDD/VSL_translator_models` | `v3_bilstm/best.keras` | keras_lambda (SUSPICIOUS), keras_lambda (SUSPICIOUS) |
| `TEiXDD/VSL_translator_models` | `v3_bilstm/vsl_model.keras` | keras_lambda (SUSPICIOUS), keras_lambda (SUSPICIOUS) |
| `gaurangdave/mnist_cnn` | `exp_functional_model.keras` | none |
| `gaurangdave/mnist_cnn` | `exp_model_version_2.keras` | none |
| `Sag1012/machine-translation` | `BiLSTM/my_model (1).keras` | none |
| `Sag1012/machine-translation` | `BiLSTM_2/my_model_1.keras` | none |
| `0xgr3y/Arch-Building-Image-Classification` | `fine_tuning_swa.keras` | keras_custom_object (SUSPICIOUS), keras_custom_object (SUSPICIOUS) |
| `0xgr3y/Arch-Building-Image-Classification` | `models_keras/fine_tuning.keras` | keras_custom_object (SUSPICIOUS), keras_custom_object (SUSPICIOUS), keras_custom_object (SUSPICIOUS) |
| `tanganke/clip-vit-base-patch32_emnist_letters` | `emnist_model.keras` | none |
| `GilangF/fundus-stego-models` | `best_lsb01.keras` | none |
| `GilangF/fundus-stego-models` | `best_lsb02.keras` | none |
| `nopesadly/Audio-to-Midi` | `best_multi_instrument (best).keras` | keras_custom_object (SUSPICIOUS) |
| `brainglobe/cellfinder_single_channel_default` | `resnet50_single_channel.keras` | none |
| `niobures/YAMNet` | `yamnetp_ahead_ds/yamnetp_ahead_ds_24dB.keras` | keras_external_load (SUSPICIOUS) |
| `niobures/YAMNet` | `yamnetp_ahead_ds/yamnetp_ahead_ds_agc.keras` | keras_external_load (SUSPICIOUS) |
| `manpreet28111995/eca-ldnet` | `Results/Full Model Training/seed17/stage1/models/eca_ldnet_final.keras` | keras_custom_object (SUSPICIOUS), keras_custom_object (SUSPICIOUS), keras_custom_object (SUSPICIOUS), keras_custom_object (SUSPICIOUS), keras_custom_object (SUSPICIOUS), keras_custom_object (SUSPICIOUS), keras_custom_object (SUSPICIOUS), keras_custom_object (SUSPICIOUS), keras_custom_object (SUSPICIOUS), keras_custom_object (SUSPICIOUS), keras_custom_object (SUSPICIOUS), keras_custom_object (SUSPICIOUS), keras_custom_object (SUSPICIOUS), keras_custom_object (SUSPICIOUS), keras_custom_object (SUSPICIOUS), keras_custom_object (SUSPICIOUS), keras_custom_object (SUSPICIOUS), keras_custom_object (SUSPICIOUS), keras_custom_object (SUSPICIOUS), keras_custom_object (SUSPICIOUS), keras_custom_object (SUSPICIOUS) |
| `manpreet28111995/eca-ldnet` | `Results/Full Model Training/seed17/stage1/models/stage1_best.keras` | keras_custom_object (SUSPICIOUS), keras_custom_object (SUSPICIOUS), keras_custom_object (SUSPICIOUS), keras_custom_object (SUSPICIOUS), keras_custom_object (SUSPICIOUS), keras_custom_object (SUSPICIOUS), keras_custom_object (SUSPICIOUS), keras_custom_object (SUSPICIOUS), keras_custom_object (SUSPICIOUS), keras_custom_object (SUSPICIOUS), keras_custom_object (SUSPICIOUS), keras_custom_object (SUSPICIOUS), keras_custom_object (SUSPICIOUS), keras_custom_object (SUSPICIOUS), keras_custom_object (SUSPICIOUS), keras_custom_object (SUSPICIOUS), keras_custom_object (SUSPICIOUS), keras_custom_object (SUSPICIOUS), keras_custom_object (SUSPICIOUS), keras_custom_object (SUSPICIOUS), keras_custom_object (SUSPICIOUS) |

## Skipped

- `Synaptics/MobileNetV2` : no .keras file
- `erukude/cornvit` : no .keras file
- `erukude/galaxy-simplifier` : no .keras file
- `wiki-virus/hyperspectral-image-classification-using-modern-architectures-and-frameworks` best_cnn_alone.keras: zip EOCD signature not found
- `wiki-virus/hyperspectral-image-classification-using-modern-architectures-and-frameworks` best_cnn_attention.keras: zip EOCD signature not found
- `Danswer/intent-model` : no .keras file
- `zeahub/ultrapips-tusa` : no .keras file
- `inviolus/InviolusOCR` : no .keras file
