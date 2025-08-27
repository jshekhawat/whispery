## Whispery

This is a throwaway implementation of whisper from OpenAI, I was building an audio transcription lib in rust, but I didn't know the interface of Whisper, I thought if i can reimplement it in torch, I would be better able to grok it.

I think the model just sees a mel spectrograph matrix and outputs tokens directly.

I) Positional Encoding.

inject a sense of order because transformers architecture has no sense of how the vectors are ordered.

given in the paper by:

![alt text](posenc.png)

2) Single Head Attention:


