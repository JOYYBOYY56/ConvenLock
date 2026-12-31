<div align="center">

<img src="docs/icon.png" width="110" alt="ConvenLock icon">

# ConvenLock

**Lock your Mac with your voice. Unlock it with your face.**

<a href="../../releases/latest"><img src="docs/images/button-download.svg" height="44" alt="Download for Mac"></a>&nbsp;&nbsp;<a href="#work-with-me"><img src="docs/images/button-work.svg" height="44" alt="Work with me"></a>&nbsp;&nbsp;<a href="#found-a-bug"><img src="docs/images/button-bug.svg" height="44" alt="Report a bug"></a>

Free. Needs macOS 14 or later, a camera and a microphone.

[What it does](#what-it-does) · [Install](#install) · [Set up](#set-up) · [Questions](#questions)

<img src="docs/images/welcome.png" width="440" alt="The ConvenLock welcome screen">

Made by **Manav Swarnkar**

</div>

## What it does

<div align="center">
<img src="docs/images/home.png" width="380" alt="The ConvenLock home page: Face Unlock, Voice Lock, App Lock, PIN, Intruder Photo and History on one page">
</div>

| | |
|---|---|
| **Voice Lock** | Say your own phrase and your Mac locks. A voice can only lock it, never open it. |
| **Face Unlock** | Look at the camera and your Mac opens. Add a gesture with one or two hands to make it harder to fool. |
| **App Lock** | Choose apps that open only with your face and gesture, or your PIN. |
| **PIN** | Six numbers, asked before anyone can open ConvenLock, turn it off or quit it. |
| **Intruder Photo** | Takes a photo of people who try to get in, with the time and what they tried. |
| **Force-quit protection** | With a PIN set, your Mac locks if someone force quits ConvenLock. |
| **History** | Every lock, unlock and opened app, and why an unlock failed. |

Intruder Photo and the PIN are optional. The app follows your Mac's accent color, in dark and light mode.

### Private and light

- Your face, voice, password and photos stay on your Mac. ConvenLock sends nothing to its developer.
- History and photos delete themselves after 12 hours, unless you click **Save**.
- It checks only loudness until someone speaks, and stops when your Mac is locked or its screen is off. **Battery Usage** in **Voice Lock** shows an estimate. For the least battery use, choose the shortcut.

## New in 2.0

- A new design: one page, and every feature opens as a pop-up
- App Lock, PIN, Intruder Photo, Force-quit protection and Battery Usage
- A 30-second tour of the whole app

## Install

1. Download `ConvenLock.dmg` from the [latest release](../../releases/latest).
2. Open it and drag **ConvenLock** into **Applications**.
3. Open **ConvenLock** from Applications.

> [!NOTE]
> macOS warns you the first time, because ConvenLock is not registered with Apple. Close the warning, open **System Settings > Privacy & Security**, scroll down and click **Open Anyway**.

## Set up

A 30-second tour shows the whole app the first time. To see it again, open **App settings** and click **Show Tour**. Click any feature to read what it does, what happens if someone tries to get around it, and its limit.

A guide opens the first time and takes about two minutes. macOS asks a few questions on the way. **Click Allow each time, and choose Always Allow whenever you see it.** A small hint in the ConvenLock window shows which button to click.

### 1. Save your face

<img src="docs/images/face.png" width="420" alt="The face step, with the button to set up your face and the camera question to allow">

Click **Set Up Face** (it says **Change Face** once a face is saved) and allow the camera. Choose face only, one hand or two hands, then hold still. It counts down from 3 and takes the picture. ConvenLock then tells you if your gesture is easy to repeat. Click **Save** if it looks right.

> [!TIP]
> Good gestures use fingers that are fully straight or fully folded. Stretch your thumb out or tuck it in, and turn your palm to the camera so every finger can be seen.

### 2. Let it unlock your Mac

<img src="docs/images/password.png" width="420" alt="The password step, with Save Password and Allow Accessibility buttons and the two macOS questions">

Click **Save Password** and type the password you use to log in. Then click **Allow Accessibility** and **Open System Settings**.

In **Privacy & Security**, open **Device Control and Data Access**. On older versions of macOS it is called **Accessibility**.

<img src="docs/images/privacy.png" width="620" alt="System Settings, with Privacy and Security selected and Device Control and Data Access in the list">

Turn on the switch next to **ConvenLock**.

<img src="docs/images/switch.png" width="620" alt="The ConvenLock switch turned on in System Settings">

### 3. Teach it your voice

Type a phrase of two or more everyday English words, like "please lock the mac". Avoid names and rare words like Jarvis or Omega, because they are often heard wrong. Click **Teach My Voice**. Allow the microphone and speech recognition, then click **Record** and say your phrase. Do this five times.

## Use it

| To | Do this |
|---|---|
| **Lock** | Pause, say your phrase, then pause again |
| **Lock with a shortcut** | Choose it next to **Listen** in **Voice Lock**. Then press **Control + Option + V** and say your phrase |
| **Unlock** | Look at the camera and hold your gesture. With face only, press any key first |
| **Open a locked app** | Look at the camera and hold your gesture, or type your PIN |
| **See who tried** | Open **Intruder Photo** or **History** |
| **Turn off** | Click the lock icon in the menu bar, then **Disable** |

### Lock an app

Click **App Lock**, then **Choose Apps…**, and turn on the apps to lock. Set a 6-digit PIN if you don't have one yet. An app locks again when you quit or hide it, close its last window, leave it for 5 minutes, or open your Mac without your face.

If only your gesture is wrong, the camera tries again after 10 seconds. If the face is wrong, it tries again after 30 seconds. You can type your PIN at any time.

Websites you saved as apps, such as Chrome shortcuts, are in the list too if they open in their own window. One that opens as a normal tab can't be locked alone, so lock the browser instead.

App Lock keeps friends and family out. It is not strong security: notifications can still show, and someone who knows Macs very well can still get around it.

### See who tried to get in

Turn on **Intruder Photo**. It takes a photo after every wrong PIN, whoever types it, and after a failed face check. What happened, the date and the time are written on the photo.

Photos delete themselves after 12 hours. To keep one, click **Save…** and choose:

- **Keep in ConvenLock:** it stays in the app until you delete it.
- **Download…:** makes a file that you can send to people.

Tell people who share your Mac that you use it, and check your local rules about taking photos of others.

### If someone tries to get in

| They | ConvenLock |
|---|---|
| Type a wrong PIN | Takes a photo each time, if Intruder Photo is on |
| Type 5 wrong PINs | Turns off the PIN box for 30 seconds. Each locked app counts on its own |
| Show the wrong face to a locked app | Takes a photo, if Intruder Photo is on, and tries again after 30 seconds. Your PIN still works |
| Show your face with the wrong gesture | Keeps the app locked and tries again after 10 seconds |
| Open an app you left open | Hides the app after 5 minutes in the background and asks again |
| Force quit ConvenLock | Locks your Mac and starts again |

> [!WARNING]
> ConvenLock is for convenience, not strong security. A photo, video or recording may fool it, and face only is the weakest option. Keep your password and Touch ID as a backup.

## Questions

<details>
<summary><b>Does it still work when I close the window?</b></summary>

Yes. Closing the window only hides it, and the dot under its Dock icon shows that ConvenLock is still running. To stop it, click the lock icon in the menu bar and choose **Quit**.
</details>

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

macOS always asks for your password first after a restart. Type it once, and after that your face and voice work by themselves. Keep **Launch at login** turned on in ConvenLock, or it will not run after a restart.
</details>

<details>
<summary><b>It doesn't hear my phrase. What can I do?</b></summary>

Use everyday words, pause before and after the phrase, and turn down music or TV. ConvenLock does not listen all the time in Low Power Mode. You can also switch to the shortcut, which works better in noisy rooms. If it still fails, click **Teach Again** in the room where you use your Mac.
</details>

<details>
<summary><b>I forgot my PIN. What now?</b></summary>

Click **Forgot PIN?** and confirm with Touch ID or your Mac password. Then set a new one in **PIN**. If someone force quits ConvenLock while a PIN is set, your Mac locks and ConvenLock starts again.
</details>

<details>
<summary><b>I changed my Mac password. What now?</b></summary>

Open ConvenLock and save the new one in **Mac password**.
</details>

<details>
<summary><b>How do I update it?</b></summary>

ConvenLock asks GitHub once a day for the newest version number. When there is one, the app and its lock icon menu show a button that opens the download page. Install it like the first time. When you move from version 1.28 or older, macOS asks for the permissions once more. You can turn the check off in **App settings**.
</details>

<details>
<summary><b>How do I remove it?</b></summary>

In ConvenLock, click **Erase…** in **App settings** to delete your saved data. Quit the app, then move it to the Trash.
</details>

<details>
<summary><b>Which Macs has it been tested on?</b></summary>

This is an early version, tested on one Apple M5 Mac. If something doesn't work on yours, click **Contact Support** in the app, then **Mail Me**. You can write from any email. Or open an issue here.
</details>

## Found a bug?

Write to **[codinghahahahaahhaa@gmail.com](mailto:codinghahahahaahhaa@gmail.com?subject=ConvenLock%20bug)**, or open an issue here. Tell me your Mac model, your macOS version and what you did just before it happened. Never send your password or PIN. Ideas are welcome too.

## Work with me

I'm Manav, a Computer Science and AI student. I build websites and Mac apps. ConvenLock is one of them.

Want a website or an app of your own, or need help with one? This is how it goes:

1. **You tell me your idea.** What it should do, who it is for, and any site or app you like the feel of.
2. **We agree on the plan.** What I will make, the price and the date, before any work starts.
3. **I build it and show you.** You try it and tell me what to change.
4. **It goes live when you say yes.**

Write to **[manav.swarnkar.27@gmail.com](mailto:manav.swarnkar.27@gmail.com?subject=Work%20with%20me)**. A few lines about your idea are enough to start.

## Build from source

Open `ConvenLock.xcodeproj` in Xcode 27 or later and press Run.

## License

The code is under the [MIT License](LICENSE). The face and voice models have [their own terms](THIRD_PARTY_NOTICES.md), and the face model is for non-commercial use only.

---

<div align="center">

Made by **[Manav Swarnkar](https://github.com/JOYYBOYY56)**

</div>
