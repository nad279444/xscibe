# XScribe

XScribe turns audio into searchable transcripts and lets people explore what was said through written and spoken conversation.

## Language

### Modes

**File transcription**:
The workflow that turns an **Audio source** into a **Transcript** for review.
_Avoid_: decode, upload flow

**Audio source**:
The audio supplied to **File transcription**, either an uploaded file or one captured from a microphone.
_Avoid_: upload, recording

**Live transcription**:
Transcription of microphone speech as it is spoken, showing partial text while listening.
_Avoid_: live mode, streaming transcription

**Voice chat**:
A spoken conversation about a **Transcript**.
_Avoid_: voice link, voice mode

### Transcript structure

**Transcript**:
The result of **File transcription** or **Live transcription**: full text, a duration, and timed **Segment**s.
_Avoid_: result, decoding output

**Segment**:
A timed portion of a **Transcript** made up of **Word**s and carrying reliability information.
_Avoid_: caption, chunk

**Word**:
A timed token within a **Segment** used to seek to a point in the audio.
_Avoid_: token

**Guard flag**:
A reason a **Segment** may be unreliable, such as repetition or a known hallucination.
_Avoid_: warning, error

**Flagged segment**:
A **Segment** carrying at least one **Guard flag**.
_Avoid_: unreliable caption
