# Pokemon Classifier

150종의 포켓몬을 분류해주는 Pokemon Classifier입니다.

## Experiment 1

ResNet의 pre-trained weight를 이용하여 높은 성능의 모델을 만듭니다.<br>
feature extractor 부분은 freeze하고 classifier만 학습하는 frozen 방식과, 전체 network를 학습하는 fine-tuning 방식을 비교해보았습니다.<br>
데이터셋의 특성상(약 7,000장, 150개 클래스), 가장 작은 모델인 ResNet-18 모델을 사용하였습니다.

### Settings
1. Dataset<br>
train:val:test = 8:1:1 split (class 비율 유지)
2. Data Augmentation<br>
RandomResizedCrop(224), RandomHorizontalFlip, RandomRotation(15), ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2)
3. Optimizer<br>
frozen: AdamW, lr=1e-3, weight_decay=1e-4<br>
fine-tuning: AdamW, lr=1e-4, weight_decay=1e-4

### Results

#### frozen 
<img src='resnet18_freeze.png'>

<b>Accuracy : 0.7991 /
Precision: 0.8233 /
Recall   : 0.7948 /
F1-Score : 0.7888</b>

#### fine-tuning 
<img src='resnet18_fine_tuned.png'>

<b>Accuracy : 0.9282 /
Precision: 0.9310 /
Recall   : 0.9202 /
F1-Score : 0.9179</b>

classifier만 학습하는 frozen 방식보다 전체 network를 학습하는 fine-tuning 방식이 더 좋은 성능을 보이며, 학습 과정에서도 더 안정적이고 빠른 수렴을 보입니다.(fine-tuning 방식은 epoch 30에서 중지함)


## Experiment2

ResNet보다 더 작지만, compatible한 모델을 만들어 보았습니다.<br>
ResNet-18의 trainable paramter 수(11,253,462 / 11.25M)보다 22배 이상 작은 ShuffleNetV2 모델(495,542 / 0.5M)을 사용하였습니다.<br>
ShuffleNetV2 학습 시 pre-trained weight를 이용하여 fine-tuning 하였습니다.

### Settings
위의 Experiment1과 동일한 설정을 사용하였습니다.
1. Dataset<br>
train:val:test = 8:1:1 split (class 비율 유지)
2. Data Augmentation<br>
RandomResizedCrop(224), RandomHorizontalFlip, RandomRotation(15), ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2)
3. Optimizer<br>
AdamW, lr=1e-4, weight_decay=1e-4

### Results

#### ShuffleNetV2
<img src='shufflenet_fine_tuned.png'>

<b>Accuracy : 0.8799 /
Precision: 0.8950 /
Recall   : 0.8781 /
F1-Score : 0.8767</b>

Experiment1의 ResNet-18 fine-tuning 모델보다 낮은 성능을 보이지만, 모델의 capacity 대비 준수한 성능을 보입니다.<br>

하지만 성능을 더 높이기 위해서, ResNet-18 모델을 teacher model로 활용하여 knowledge distillation(KD)을 적용하였습니다.<br>
간단히 두 모델의 logit을 이용하여 KL divergence loss를 최소화하도록 추가적인 loss를 사용하였고, 이때 temperature(T) 값은 student model이 기본적으로 높은 성능을 보이므로 T=10으로 설정하였습니다.

#### ShuffleNetV2 with KD (ResNet-18 teacher)
<img src='shufflenet_KD.png'>

<b>Accuracy : 0.9224 /
Precision: 0.9348 /
Recall   : 0.9193 /
F1-Score : 0.9187</b>

ShuffleNetV2 모델의 작은 capacity는 유지한 채, ResNet-18 모델과 거의 유사한 성능을 달성하였습니다.

## 정리
| Experiments | Accuracy | Precision | Recall | F1-Score |
|-------|-------|-------|-------|-------|
| ResNet18-frozen (11.25M) | 0.7991 | 0.8233 | 0.7948 | 0.7888 |
| ResNet18-fine-tuning (11.25M) | **0.9282** | 0.9310 | **0.9202** | 0.9179 |
| ShuffleNetV2-fine-tuning (0.5M) | 0.8799 | 0.8950 | 0.8781 | 0.8767 |
| ShuffleNetV2-KD (0.5M) | 0.9224 | **0.9348** | 0.9193 | **0.9187** |

## DEMO

여기에서 직접 모델을 테스트해보실 수 있습니다: [데모 페이지 바로가기](https://pokemonclassifier-jinhyeokryu.streamlit.app/)

<img src='demo.png'>
