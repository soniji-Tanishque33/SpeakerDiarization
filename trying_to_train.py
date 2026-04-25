import torch
from pyannote.core import notebook, Segment
from pyannote.database import registry, FileFinder
from pyannote.audio.tasks import VoiceActivityDetection, SpeakerDiarization
from pyannote.audio.models.segmentation import PyanNet
import pytorch_lightning as pl
from pyannote.audio import Inference, Model
from copy import deepcopy
import time
# from torch.utils.data import DataLoader

start = time.time()
notebook.crop = Segment(210, 240)
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print("DEVICE: ", device)

registry.load_database("Ali_meeting/pyannote/database.yml")
ali = registry.get_protocol("ALI.SpeakerDiarization.MyProtocol", preprocessors = {"audio" : FileFinder()})

print(type(ali))
vad_task = VoiceActivityDetection(ali, duration=2.0, batch_size=128)
vad_model = PyanNet(task=vad_task, sincnet={'stride': 10})
vad_model.to(device)
# train_dataloader = DataLoader(vad_model, batch_size=128, num_workers=1)

trainer = pl.Trainer(accelerator="gpu", max_epochs=5)
trainer.fit(vad_model)


"""
test_file = next(ali.test())
# vad = Inference(vad_model)

# vad_probability = vad(test_file)
# print(vad_probability)
"""
pretrained = Model.from_pretrained("pyannote/segmentation-3.0", use_auth_token="")


seg_task = SpeakerDiarization(ali, duration=10.0, max_speakers_per_chunk=3, max_speakers_per_frame=2)


""" NOT USEFULLL FOR DISCRETE DER"""
# def custom_loader(file):
#    uri = file["uri"]
#    wave_path = f"/export/home/nlp1/diarisation/Tanishque/Ali_meeting/pyannote/Ali_meetingcorpus/{uri}.wav"
#    return wave_path

def test(model, protocol, subset="test"):
    from pyannote.audio.utils.signal import binarize
    from pyannote.audio.utils.metric import DiscreteDiarizationErrorRate
    from pyannote.audio.pipelines.utils import get_devices

    (device,) = get_devices(needs=1)
    metric = DiscreteDiarizationErrorRate()
    files = list(getattr(protocol, subset)())
    inference = Inference(model, device=device)
    for file in files:
        reference = file["annotation"]
        hypothesis = binarize(inference(file))
        print(hypothesis)
        uem = file["annotated"]
        _ = metric(reference, hypothesis, uem=uem)
    print("DER : ", abs(metric), "\n")
    return abs(metric)

der_pretrained = test(model=pretrained, protocol=ali, subset="test")
print(f"Local DER (pretrained) = {der_pretrained * 100:.3f}%")

finetuned = deepcopy(pretrained)
print("finetuned\n")
finetuned.task = seg_task
print("fine task\n")
torch.backends.cudnn.enabled=False
# finetuned.train()
trainer = pl.Trainer(accelerator="gpu", max_epochs=5)
trainer.fit(finetuned)

print("trainer fitt")
der_finetuned = test(model=finetuned, protocol=ali, subset="test")
print(f"Local DER (finetuned) = {der_finetuned * 100:.3f}%")

end = time.time()
print(f"Time taken = {end - start} seconds")

print("DONE!!")






