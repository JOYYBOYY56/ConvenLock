# Third-party models

The MIT License in this repository covers ConvenLock's own code. The two recognition models have their own terms.

## FaceNet (face recognition)

`ConvenLock/FaceNet.mlpackage` is converted to Core ML from [facenet-pytorch](https://github.com/timesler/facenet-pytorch), weights `20180402-114759-vggface2`. It was trained on the VGGFace2 dataset, which was released for research. Please treat this model as **for non-commercial use only**, and check the dataset's terms before any other use.

facenet-pytorch is published under this license:

```
MIT License

Copyright (c) 2019 Timothy Esler

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
```

## WeSpeaker (voice recognition)

`ConvenLock/VoiceNet.mlpackage` is converted to Core ML from the ResNet34-LM model of [WeSpeaker](https://github.com/wenet-e2e/wespeaker), trained on VoxCeleb. WeSpeaker states that its VoxCeleb models follow the [Creative Commons Attribution 4.0 International License](https://creativecommons.org/licenses/by/4.0/). Changes: the audio front end was built into the model, the input length was fixed at 3 seconds, and most weights were stored at half precision.
