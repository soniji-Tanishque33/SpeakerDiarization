# 🎙️ Speaker Diarization Fine-Tuning with PyAnnote

A complete pipeline for **speaker diarization** using `pyannote.audio`, including:
- Custom dataset integration  
- Voice Activity Detection (VAD) training  
- Fine-tuning a pretrained segmentation model  
- Evaluation using **Diarization Error Rate (DER)**  

---

## 🚀 Overview

This project focuses on adapting state-of-the-art diarization models to a **custom meeting corpus**.

Pipeline:
1. Load custom dataset using `pyannote.database`
2. Train a **Voice Activity Detection (VAD)** model
3. Fine-tune a pretrained segmentation model (`pyannote/segmentation-3.0`)
4. Evaluate performance using **Diarization Error Rate (DER)**

---

## 🧠 Key Concepts

- **Speaker Diarization** → *Who spoke when?*  
- **VAD (Voice Activity Detection)** → Detect speech vs silence  
- **Segmentation Model** → Frame-level speaker activity prediction  
- **DER (Diarization Error Rate)** → Main evaluation metric  

---

## 📊 Metrics

### 🎯 Diarization Error Rate (DER)

DER = (False Alarm + Missed Speech + Speaker Confusion) / Total Speech

Lower is better ✅

| Model        | Description                         | Expected DER |
|-------------|-------------------------------------|-------------|
| Pretrained  | `pyannote/segmentation-3.0`          | ~18–25%     |
| Fine-tuned  | After training on custom dataset     | ↓ Improved  |

> ⚠️ Exact values depend on dataset quality, domain mismatch, and speaker overlap.

---

## 🏗️ Project Structure
```
Ali_meeting/
├── pyannote/
│ └── database.yml
├── lists/
│ ├── train.meetings.txt
│ ├── dev.meetings.txt
│ └── test.meetings.txt
├── only_words/
│ └── rttms/
│ ├── train/
│ ├── dev/
│ └── test/
├── uems/
│ ├── train/
│ ├── dev/
│ └── test/
└── Ali_meetingcorpus/
└── *.wav
```


---

## ⚙️ Installation

```bash
conda create -n diarization python=3.10
conda activate diarization

pip install torch torchaudio
pip install pyannote.audio pytorch-lightning
pip install pyannote.database
```

### 📂 Dataset Configuration

**database.yml**
```yaml
Databases:
  ALI: Ali_meetingcorpus/{uri}.wav

Protocols:
  ALI:
    SpeakerDiarization:
      MyProtocol:
        scope: file
        train:
          uri: ../lists/train.meetings.txt
          annotation: ../only_words/rttms/train/{uri}.rttm
          annotated: ../uems/train/{uri}.uem
        development:
          uri: ../lists/dev.meetings.txt
          annotation: ../only_words/rttms/dev/{uri}.rttm
          annotated: ../uems/dev/{uri}.uem
        test:
          uri: ../lists/test.meetings.txt
          annotation: ../only_words/rttms/test/{uri}.rttm
          annotated: ../uems/test/{uri}.uem
```

### 🏋️ Training Pipeline

**1️⃣ Load Dataset**
```python
from pyannote.database import registry, FileFinder

registry.load_database("database.yml")
protocol = registry.get_protocol(
    "ALI.SpeakerDiarization.MyProtocol",
    preprocessors={"audio": FileFinder()}
)
```

**2️⃣ Train VAD Model**
```python
from pyannote.audio.tasks import VoiceActivityDetection
from pyannote.audio.models.segmentation import PyanNet
import pytorch_lightning as pl

vad_task = VoiceActivityDetection(protocol, duration=2.0)
vad_model = PyanNet(task=vad_task)

trainer = pl.Trainer(accelerator="gpu", max_epochs=5)
trainer.fit(vad_model)
```

**3️⃣ Load Pretrained Model**
```python
from pyannote.audio import Model

pretrained = Model.from_pretrained("pyannote/segmentation-3.0")
```

**4️⃣ Fine-tune for Diarization**
```python
from pyannote.audio.tasks import SpeakerDiarization
from copy import deepcopy

seg_task = SpeakerDiarization(protocol, duration=10.0)

finetuned = deepcopy(pretrained)
finetuned.task = seg_task

trainer.fit(finetuned)
```

**5️⃣ Evaluation**
```python
from pyannote.audio.utils.metric import DiscreteDiarizationErrorRate

metric = DiscreteDiarizationErrorRate()

# Example output:
# Local DER (pretrained) = XX.XXX%
# Local DER (finetuned) = XX.XXX%
```

### 📈 Results

| Model      | DER   |
|------------|-------|
| Pretrained | XX.X% |
| Fine-tuned | XX.X% |
| Improvement| ↓ XX% |

*Replace with your actual results.*

---

## 🔥 Key Features
✅ Custom dataset integration using pyannote.database  
✅ End-to-end diarization pipeline  
✅ Fine-tuning on domain-specific audio  
✅ GPU training support  
✅ Modular evaluation setup  

## ⚠️ Common Issues
❌ **AttributeError: 'str' object has no attribute 'pop'**  
*Cause:* Incorrect YAML structure  
*Fix:* Ensure protocol is a dictionary  

❌ **Missing scope**  
`scope: file`  

❌ **Audio not loading**  
`preprocessors={"audio": FileFinder()}`  

---

## 📌 Future Improvements
- Overlap-aware diarization
- End-to-end clustering
- Data augmentation strategies
- Integration with ASR (Speech-to-Text)

## 🤝 Acknowledgements
- pyannote.audio
- HuggingFace pretrained models
- PyTorch Lightning

## 💡 Author
**Tanishque Soni**  
Mathematics & Computing @ IIT Dharwad  
AI/ML | Quant | Systems  

⭐ *If you found this useful, give it a ⭐ on GitHub!*
