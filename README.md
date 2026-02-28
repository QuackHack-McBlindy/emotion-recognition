# **Emotional Recognition**

This repo uses the model [firdhokk/speech-emotion-recognition-with-openai-whisper-large-v3](https://huggingface.co/firdhokk/speech-emotion-recognition-with-openai-whisper-large-v3/tree/main) *(automaticcaly downloaded)*  
Thanks to his great work.    


**Quick run it:**

```bash
# Record audio
$ nix develop github:QuaackHack-McBlindy/emotion-recognition -c bash record_audio.sh

# Then run emotion recognition
$ nix run github:QuaackHack-McBlindy/emotion-recognition -- file.wav
```

   
or using `nix-shell`:  

```bash
$ git clone https://github.com/QuaackHack-McBlindy/emotion-recognition
$ cd emotion-recognition
$ nix-shell
$ bash record_audio.sh
$ python emo.py file.wav
```

