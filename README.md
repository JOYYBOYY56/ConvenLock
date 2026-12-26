<div align="center">

<img src="docs/icon.png" width="110" alt="ConvenLock icon">

# ConvenLock

**Lock your Mac with your voice. Unlock it with your face.**

[Download](../../releases/latest) · [Set up](#set-up) · [Questions](#questions) · [License](#license)

<img src="docs/images/welcome.png" width="440" alt="The ConvenLock welcome screen">

Made by **Manav Swarnkar**

</div>

## Features

- **Voice lock:** say your own phrase and your Mac locks. It checks that the voice is yours.
- **Face unlock:** use your face only, or add a gesture with one or two hands.
- **Private:** your face, voice and password stay on your Mac.
- **Light on battery:** the microphone turns off when your Mac is locked or its screen is off.
- **Recent activity:** see each unlock, and why one failed.

## Install

You need macOS 14 or later, a camera and a microphone.

1. Download `ConvenLock.dmg` from the [latest release](../../releases/latest).
2. Open it and drag **ConvenLock** into **Applications**.
3. Open **ConvenLock** from Applications.

> [!NOTE]
> macOS warns you the first time, because ConvenLock is not registered with Apple. Close the warning, open **System Settings > Privacy & Security**, scroll down and click **Open Anyway**.

## Set up

A guide opens the first time and takes about two minutes. macOS asks a few questions on the way. **Click Allow each time, and choose Always Allow whenever you see it.** A small hint on screen shows which button to click.

### 1. Save your face

<img src="docs/images/face.png" width="420" alt="The face step, with the button to set up your face and the camera question to allow">

Click **Set Up Face** (it says **Change Face** once a face is saved) and allow the camera. Choose face only, one hand or two hands, then hold still. It counts down from 3 and takes the picture. Click **Save** if it looks right.

### 2. Let it unlock your Mac

<img src="docs/images/password.png" width="420" alt="The password step, with Save Password and Allow Accessibility buttons and the two macOS questions">

Click **Save Password** and type the password you use to log in. Then click **Allow Accessibility** and **Open System Settings**.

In **Privacy & Security**, open **Device Control and Data Access**. On older versions of macOS it is called **Accessibility**.

<img src="docs/images/privacy.png" width="620" alt="System Settings, with Privacy and Security selected and Device Control and Data Access in the list">

Turn on the switch next to **ConvenLock**.

<img src="docs/images/switch.png" width="620" alt="The ConvenLock switch turned on in System Settings">

### 3. Teach it your voice

<img src="docs/images/voice.png" width="420" alt="The voice step, with a box for the phrase, the Teach My Voice button and the two questions to allow">

Type any phrase of two or more words and click **Teach My Voice**. Allow the microphone and speech recognition, then say that exact phrase five times, pausing after each one.

## Use it

| To | Do this |
|---|---|
| **Lock** | Pause, say your phrase, then pause again |
| **Unlock** | Look at the camera and hold your gesture. With face only, press any key first |
| **Turn off** | Click the lock icon in the menu bar, then **Disable** |

> [!WARNING]
> ConvenLock is for convenience, not strong security. A photo, video or recording may fool it, and face only is the weakest option. Keep your password and Touch ID as a backup.

## Questions

<details>
<summary><b>Why does it need my Mac password?</b></summary>

macOS has no face unlock for apps, so ConvenLock types your password on the lock screen when it recognizes you. The password is kept in the macOS Keychain.
</details>

<details>
<summary><b>I clicked Don't Allow. What now?</b></summary>

Open **System Settings > Privacy & Security**, choose the camera, microphone or speech recognition, and turn on ConvenLock.
</details>

<details>
<summary><b>Why does it ask for my password after a restart?</b></summary>

macOS always asks for your password first after a restart. ConvenLock works once you have logged in.
</details>

<details>
<summary><b>How do I remove it?</b></summary>

In ConvenLock, click **Erase…** under Options to delete your saved data. Quit the app, then move it to the Trash.
</details>

<details>
<summary><b>Which Macs has it been tested on?</b></summary>

This is an early version, tested on one Apple M5 Mac. If something doesn't work on yours, please open an issue.
</details>

## Build from source

Open `ConvenLock.xcodeproj` in Xcode 27 or later and press Run.

## License

The code is under the [MIT License](LICENSE). The face and voice models have [their own terms](THIRD_PARTY_NOTICES.md), and the face model is for non-commercial use only.
