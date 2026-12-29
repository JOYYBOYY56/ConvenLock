#!/bin/bash
# Builds ConvenLock and packs it into ConvenLock.dmg in your Downloads folder.
# Run:  bash ~/ConvenLock/make_dmg.sh
set -euo pipefail
cd "$(dirname "$0")"

work="$(mktemp -d)"
device=""
cleanup() {
  if [ -n "$device" ]; then hdiutil detach "$device" -force -quiet || true; fi
  rm -rf "$work"
}
trap cleanup EXIT

# An older ConvenLock disk may still be open, so eject it first
for disk in /Volumes/ConvenLock*; do
  if [ -d "$disk" ]; then
    echo "Ejecting $disk"
    hdiutil detach "$disk" -force -quiet || true
  fi
done
if [ -e /Volumes/ConvenLock ]; then
  echo "The ConvenLock disk could not be ejected. Close its window, then run this again."
  exit 1
fi

# Use the full Xcode app, even if the Mac is set to the command line tools.
if ! xcodebuild -version >/dev/null 2>&1; then
  xcode="/Applications/Xcode.app"
  if [ ! -d "$xcode" ]; then
    xcode="$(mdfind "kMDItemCFBundleIdentifier == 'com.apple.dt.Xcode'" | head -n 1)"
  fi
  if [ -z "$xcode" ]; then
    echo "Xcode was not found. Install it from the App Store, then run this again."
    exit 1
  fi
  export DEVELOPER_DIR="$xcode/Contents/Developer"
fi

echo "Building ConvenLock..."
xcodebuild -project ConvenLock.xcodeproj -scheme ConvenLock -configuration Release \
  -destination "generic/platform=macOS" -derivedDataPath "$work/build" \
  CODE_SIGN_INJECT_BASE_ENTITLEMENTS=NO -quiet build

# Sign every version with the same certificate, so macOS keeps the permissions after an update.
# The first time, macOS asks to use the key: type your Mac password and click Always Allow.
app="$work/build/Build/Products/Release/ConvenLock.app"
key="$(security find-identity -p codesigning | awk '/"ConvenLock Signing"/ {print $2; exit}')"
# Without these two rights, macOS blocks the camera and microphone even when their switches are on
rights="$work/rights.plist"
cat > "$rights" <<'PLIST'
<?xml version="1.0" encoding="UTF-8"?>
<!DOCTYPE plist PUBLIC "-//Apple//DTD PLIST 1.0//EN" "http://www.apple.com/DTDs/PropertyList-1.0.dtd">
<plist version="1.0">
<dict>
  <key>com.apple.security.device.camera</key><true/>
  <key>com.apple.security.device.audio-input</key><true/>
</dict>
</plist>
PLIST
codesign --force --sign "${key:--}" --timestamp=none --options runtime --entitlements "$rights" \
  --preserve-metadata=identifier "$app"
codesign --verify --strict "$app"
signed="$(codesign -d --entitlements - --xml "$app" 2>/dev/null)"
if [[ "$signed" != *device.camera* || "$signed" != *device.audio-input* ]]; then
  echo "The camera or microphone right is missing, so this version would not work. Stopped."
  exit 1
fi
if [ -n "$key" ]; then
  echo "Signed with ConvenLock Signing"
else
  echo "WARNING: the ConvenLock Signing certificate was not found in Keychain Access."
  echo "This version works, but macOS will ask for every permission again after the update."
fi

mkdir -p "$work/disk/.background"
ditto "$app" "$work/disk/ConvenLock.app"
cp docs/dmg-background.png "$work/disk/.background/background.png"
ln -s /Applications "$work/disk/Applications"

echo "Making the disk image..."
size=$(( $(du -sm "$work/disk" | cut -f1) + 30 ))
hdiutil create -volname "ConvenLock" -srcfolder "$work/disk" -fs HFS+ -format UDRW \
  -size "${size}m" "$work/rw.dmg" >/dev/null
device="$(hdiutil attach "$work/rw.dmg" -readwrite -noverify -noautoopen | awk '/^\/dev\// {print $1; exit}')"

# Lay out the window. macOS asks once to let Terminal control Finder: click Allow.
osascript <<'APPLESCRIPT'
tell application "Finder"
  tell disk "ConvenLock"
    open
    set w to container window
    set current view of w to icon view
    set toolbar visible of w to false
    set statusbar visible of w to false
    set bounds of w to {200, 80, 1120, 808}
    set o to icon view options of w
    set arrangement of o to not arranged
    set icon size of o to 128
    set text size of o to 16
    set background picture of o to file ".background:background.png"
    set position of item "ConvenLock.app" to {260, 140}
    set position of item "Applications" to {660, 140}
    update without registering applications
    delay 2
    close
  end tell
end tell
APPLESCRIPT

sync
hdiutil detach "$device" -quiet || { sleep 3; hdiutil detach "$device" -force -quiet; }
device=""
hdiutil convert "$work/rw.dmg" -format UDZO -ov -o "$HOME/Downloads/ConvenLock.dmg" >/dev/null

echo "Done: $HOME/Downloads/ConvenLock.dmg"
open -R "$HOME/Downloads/ConvenLock.dmg"
