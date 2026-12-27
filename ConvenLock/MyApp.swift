import SwiftUI
import Combine
import Security
import AVFoundation
import Vision
import CoreML
import CoreImage
import ServiceManagement
import Speech
import AudioToolbox
import CoreAudio
import CoreMedia
import Carbon.HIToolbox
import CryptoKit
import LocalAuthentication
import UniformTypeIdentifiers
import IOKit
import IOKit.pwr_mgt
import IOKit.ps

// The Neural Engine uses far less energy than the graphics chip
nonisolated func efficientModels() -> MLModelConfiguration {
    let settings = MLModelConfiguration()
    settings.computeUnits = .cpuAndNeuralEngine
    return settings
}

nonisolated struct Face: Sendable { let box: CGRect; let print: [Double] }
nonisolated struct Hand: Sendable { let wrist: CGPoint; let box: CGRect; let pose: [Double] }
nonisolated struct Seen: Sendable { let faces: [Face]; let hands: [Hand]; let image: CGImage?; let aspect: Double }

nonisolated final class Camera: NSObject, AVCaptureVideoDataOutputSampleBufferDelegate, @unchecked Sendable {
    private let session = AVCaptureSession()
    private let queue = DispatchQueue(label: "convenlock.camera")
    private let context = CIContext()
    private let model: MLModel? = Bundle.main.url(forResource: "FaceNet", withExtension: "mlmodelc")
        .flatMap { try? MLModel(contentsOf: $0, configuration: efficientModels()) }
    private var frame = 0
    private var wantImage = false
    private var needHands = true
    private var handler: (@Sendable (Seen) -> Void)?

    func start(wantImage: Bool, needHands: Bool, _ handler: @escaping @Sendable (Seen) -> Void) {
        queue.async {
            self.wantImage = wantImage
            self.needHands = needHands
            self.handler = handler
            if self.session.inputs.isEmpty {
                guard let device = AVCaptureDevice.default(for: .video),
                      let input = try? AVCaptureDeviceInput(device: device) else { return }
                let output = AVCaptureVideoDataOutput()
                output.alwaysDiscardsLateVideoFrames = true
                output.setSampleBufferDelegate(self, queue: self.queue)
                if self.session.canSetSessionPreset(.hd1280x720) { self.session.sessionPreset = .hd1280x720 }
                self.session.addInput(input)
                self.session.addOutput(output)
            }
            if !self.session.isRunning { self.session.startRunning() }
        }
    }

    func stop() {
        queue.async {
            self.handler = nil
            self.session.stopRunning()
        }
    }

    func captureOutput(_ output: AVCaptureOutput, didOutput buffer: CMSampleBuffer,
                       from connection: AVCaptureConnection) {
        frame += 1
        guard frame % 3 == 0, let handler, let pixels = CMSampleBufferGetImageBuffer(buffer) else { return }
        let image = CIImage(cvPixelBuffer: pixels)
        let size = image.extent.size
        let vision = VNImageRequestHandler(cvPixelBuffer: pixels)
        var hands: [Hand] = []
        if needHands {
            let handRequest = VNDetectHumanHandPoseRequest()
            handRequest.maximumHandCount = 4
            try? vision.perform([handRequest])
            hands = (handRequest.results ?? []).compactMap { hand($0, size.width / size.height) }
        }
        var faces: [Face] = []
        if wantImage || !needHands || !hands.isEmpty {  // face work only when needed
            let request = VNDetectFaceRectanglesRequest()
            try? vision.perform([request])
            let boxes = (request.results ?? []).map(\.boundingBox).sorted { $0.width > $1.width }
            faces = boxes.prefix(3).compactMap { box in
                faceprint(image, box).map { Face(box: box, print: $0) }
            }
        }
        let picture = wantImage ? context.createCGImage(image, from: image.extent) : nil
        handler(Seen(faces: faces, hands: hands, image: picture, aspect: size.width / size.height))
    }

    private func faceprint(_ image: CIImage, _ box: CGRect) -> [Double]? {
        guard let model,
              let constraint = model.modelDescription.inputDescriptionsByName["face"]?.imageConstraint
        else { return nil }
        let rect = VNImageRectForNormalizedRect(box, Int(image.extent.width), Int(image.extent.height))
        let side = max(rect.width, rect.height) * 1.1
        let square = CGRect(x: rect.midX - side / 2, y: rect.midY - side / 2,
                            width: side, height: side).intersection(image.extent)
        guard let crop = context.createCGImage(image, from: square),
              let value = try? MLFeatureValue(cgImage: crop, constraint: constraint, options: [
                  .cropAndScale: VNImageCropAndScaleOption.scaleFill.rawValue]),
              let input = try? MLDictionaryFeatureProvider(dictionary: ["face": value]),
              let result = try? model.prediction(from: input)
                  .featureValue(for: "embedding")?.multiArrayValue
        else { return nil }
        return (0..<result.count).map { result[$0].doubleValue }
    }

    private func hand(_ observation: VNHumanHandPoseObservation, _ aspect: Double) -> Hand? {
        let names: [VNHumanHandPoseObservation.JointName] = [
            .wrist, .thumbCMC, .thumbMP, .thumbIP, .thumbTip,
            .indexMCP, .indexPIP, .indexDIP, .indexTip,
            .middleMCP, .middlePIP, .middleDIP, .middleTip,
            .ringMCP, .ringPIP, .ringDIP, .ringTip,
            .littleMCP, .littlePIP, .littleDIP, .littleTip]
        let points: [CGPoint?] = names.map { name in
            guard let point = try? observation.recognizedPoint(name), point.confidence > 0.2 else { return nil }
            return point.location
        }
        let visible = points.compactMap { $0 }
        guard let wrist = points[0], visible.count >= 16 else { return nil }
        // Hidden joints are stored as "not a number" and skipped when comparing
        var moved: [Double] = []
        for point in points {
            if let point {
                moved.append(Double(point.x - wrist.x) * aspect)
                moved.append(Double(point.y - wrist.y))
            } else {
                moved.append(.nan)
                moved.append(.nan)
            }
        }
        let xs = visible.map(\.x), ys = visible.map(\.y)
        let box = CGRect(x: xs.min()!, y: ys.min()!, width: xs.max()! - xs.min()!, height: ys.max()! - ys.min()!)
        return Hand(wrist: wrist, box: box, pose: moved)
    }
}

// Turns a short recording into numbers describing whose voice it is
nonisolated final class VoiceCheck: @unchecked Sendable {
    static let length = 48_000  // 3 seconds at 16 kHz
    private var loaded: MLModel?

    // Loaded once, the first time it is needed
    private var model: MLModel? {
        if loaded == nil, let url = Bundle.main.url(forResource: "VoiceNet", withExtension: "mlmodelc") {
            loaded = try? MLModel(contentsOf: url, configuration: Self.exact)
        }
        return loaded
    }

    // The processor keeps full precision. It runs only for a moment after someone speaks.
    private static var exact: MLModelConfiguration {
        let settings = MLModelConfiguration()
        settings.computeUnits = .cpuOnly
        return settings
    }

    static func usable(_ print: [Double]) -> Bool {
        !print.isEmpty && print.allSatisfy(\.isFinite) && print.contains { abs($0) > 0.0001 }
    }

    func voiceprint(_ sound: [Float]) -> [Double]? {
        let clip = Array(sound.suffix(Self.length))
        guard clip.count > 9_600, let model,
              let audio = try? MLMultiArray(shape: [1, NSNumber(value: Self.length)], dataType: .float32)
        else { return nil }
        let target = audio.dataPointer.assumingMemoryBound(to: Float.self)
        for i in 0..<Self.length { target[i] = clip[i % clip.count] }  // repeat short clips
        guard let input = try? MLDictionaryFeatureProvider(dictionary: ["audio": MLFeatureValue(multiArray: audio)]),
              let result = try? model.prediction(from: input).featureValue(for: "voiceprint")?.multiArrayValue
        else { return nil }
        let print = (0..<result.count).map { result[$0].doubleValue }
        return Self.usable(print) ? print : nil
    }

    // 1.0 means identical, around 0 means a different person
    static func similarity(_ a: [Double], _ b: [Double]) -> Double {
        var both = 0.0, first = 0.0, second = 0.0
        for i in 0..<min(a.count, b.count) {
            both += a[i] * b[i]
            first += a[i] * a[i]
            second += b[i] * b[i]
        }
        return first > 0 && second > 0 ? both / (first * second).squareRoot() : 0
    }

    static func average(_ prints: [[Double]]) -> [Double] {
        guard var total = prints.first else { return [] }
        for one in prints.dropFirst() {
            for i in 0..<min(total.count, one.count) { total[i] += one[i] }
        }
        return total
    }
}

// Listens for the lock phrase in three steps, so the costly work is rare:
// 1. measure loudness (almost free), 2. check that a short sound is your voice,
// 3. only then turn it into words. Nothing leaves this Mac.
nonisolated struct ListenRules: Sendable {
    var phrase = ""
    var heardAs: [String] = []     // how this Mac wrote down your phrase while you taught it
    var voice: [Double] = []       // empty while teaching
    var closeEnough = 0.0          // how similar a voice must be before words are checked
    var shortest = 0.35            // seconds; shorter sounds are clicks and coughs
    var longest = 2.5              // seconds; a longer sentence is not the phrase
    var loudness: Float?           // how loud your own phrase is at this Mac
    var teaching = false
}

nonisolated enum Heard: Sendable {
    case level(Float)
    case words(String, match: Bool, print: [Double], seconds: Double)
    case problem(String)
    case checking      // a recording ended and is being checked
    case ignored(String)  // why a sound did not lock the Mac
    case note(String)  // why a recording was not used, while teaching
}

nonisolated final class PhraseListener: NSObject, AVCaptureAudioDataOutputSampleBufferDelegate, @unchecked Sendable {
    private let session = AVCaptureSession()
    private let queue = DispatchQueue(label: "convenlock.voice", qos: .utility)
    private let voiceCheck = VoiceCheck()
    private var recognizer: SFSpeechRecognizer?
    private var task: SFSpeechRecognitionTask?
    private var busySince: Date?
    private var rules = ListenRules()
    private var onHeard: (@Sendable (Heard) -> Void)?
    private var running = false

    private var clip: [Float] = []
    private var speaking = false
    private var filtered: [Float] = []   // sound without low hum, waiting to be measured
    private var hum: [Float] = [0, 0, 0, 0]
    private var room: Float = -55        // how loud the room was last time
    private var recent: [Float] = []     // loudness of the last six seconds
    private var time = 0.0               // seconds of sound so far
    private var lastLoud = 0.0
    private var began = 0.0
    private var ignoring = false         // a sentence went on too long, so wait for a pause
    private var microphoneQueue: AudioQueueRef?
    private let soundQueue = DispatchQueue(label: "convenlock.microphone", qos: .utility)
    private var nonstop = 0              // checks made without a pause in between
    private var peak: Float = -70
    private var turn = 0          // ignores late answers from a cancelled check
    private var recording: Double?  // set while the Record button is in use
    private var microphone = "microphone"

    static func words(_ text: String) -> String {
        text.lowercased().components(separatedBy: CharacterSet.alphanumerics.inverted)
            .filter { !$0.isEmpty }.joined(separator: " ")
    }

    static var allowed: Bool {
        AVCaptureDevice.authorizationStatus(for: .audio) == .authorized
            && SFSpeechRecognizer.authorizationStatus() == .authorized
    }

    func askPermission(_ done: @escaping @Sendable (Bool) -> Void) {
        if AVCaptureDevice.authorizationStatus(for: .audio) == .notDetermined { HintPanel.post(.microphone) }
        AVCaptureDevice.requestAccess(for: .audio) { microphone in
            HintPanel.post(nil)
            guard microphone else { return done(false) }
            if SFSpeechRecognizer.authorizationStatus() == .notDetermined { HintPanel.post(.speech) }
            SFSpeechRecognizer.requestAuthorization { speech in
                HintPanel.post(nil)
                done(speech == .authorized)
            }
        }
    }

    func start(_ rules: ListenRules, _ onHeard: @escaping @Sendable (Heard) -> Void) {
        queue.async {
            self.rules = rules
            self.onHeard = onHeard
            guard !self.running else { return }
            if self.recognizer == nil {
                // Prefer your own English accent, then US English
                let locales = [Locale.current, Locale(identifier: "en-IN"), Locale(identifier: "en-US")]
                self.recognizer = locales.filter { $0.identifier.hasPrefix("en") }
                    .compactMap { SFSpeechRecognizer(locale: $0) }
                    .first { $0.supportsOnDeviceRecognition }
                let callbacks = OperationQueue()
                callbacks.underlyingQueue = self.queue
                self.recognizer?.queue = callbacks
            }
            guard self.recognizer != nil else {
                return onHeard(.problem("Turn on Dictation in System Settings, Keyboard, then try again"))
            }
            // Built-in microphone first, so AirPods keep their full sound quality
            let all = AVCaptureDevice.DiscoverySession(
                deviceTypes: [.microphone], mediaType: .audio, position: .unspecified).devices
            let chosen = all.first { UInt32(bitPattern: $0.transportType) == kAudioDeviceTransportTypeBuiltIn }
                ?? AVCaptureDevice.default(for: .audio)
            if let chosen, self.openMicrophone(chosen.uniqueID) {
                self.microphone = chosen.localizedName
            } else if self.session.inputs.isEmpty {  // the older way, if that did not work
                // Built-in microphone first, so AirPods keep their full sound quality
                let found = AVCaptureDevice.DiscoverySession(
                    deviceTypes: [.microphone], mediaType: .audio, position: .unspecified).devices
                let builtIn = found.first { UInt32(bitPattern: $0.transportType) == kAudioDeviceTransportTypeBuiltIn }
                guard let device = builtIn ?? AVCaptureDevice.default(for: .audio),
                      let input = try? AVCaptureDeviceInput(device: device),
                      self.session.canAddInput(input) else { return onHeard(.problem("No microphone found")) }
                let output = AVCaptureAudioDataOutput()
                output.audioSettings = [
                    AVFormatIDKey: kAudioFormatLinearPCM, AVSampleRateKey: 16_000,
                    AVNumberOfChannelsKey: 1, AVLinearPCMBitDepthKey: 16,
                    AVLinearPCMIsFloatKey: false, AVLinearPCMIsBigEndianKey: false,
                    AVLinearPCMIsNonInterleaved: false]
                output.setSampleBufferDelegate(self, queue: self.queue)
                self.session.addInput(input)
                self.session.addOutput(output)
                self.microphone = device.localizedName
            }
            self.running = true
            self.recording = nil
            self.clip = []
            self.speaking = false
            self.filtered = []
            self.recent = Array(repeating: self.room, count: 8)
            self.ignoring = false
            if self.microphoneQueue == nil { self.session.startRunning() }
        }
    }

    // Records in pieces of 0.4 seconds, so the processor can sleep in between
    private func openMicrophone(_ name: String) -> Bool {
        askForBigPieces(name)
        var format = AudioStreamBasicDescription(
            mSampleRate: 16_000, mFormatID: kAudioFormatLinearPCM,
            mFormatFlags: kLinearPCMFormatFlagIsFloat | kLinearPCMFormatFlagIsPacked,
            mBytesPerPacket: 4, mFramesPerPacket: 1, mBytesPerFrame: 4,
            mChannelsPerFrame: 1, mBitsPerChannel: 32, mReserved: 0)
        var made: AudioQueueRef?
        let result = AudioQueueNewInputWithDispatchQueue(&made, &format, 0, soundQueue) { [weak self] source, buffer, _, _, _ in
            let count = Int(buffer.pointee.mAudioDataByteSize) / MemoryLayout<Float>.size
            let start = buffer.pointee.mAudioData.assumingMemoryBound(to: Float.self)
            let sound = Array(UnsafeBufferPointer(start: start, count: count))
            AudioQueueEnqueueBuffer(source, buffer, 0, nil)
            guard let self else { return }
            self.queue.async { self.take(sound) }
        }
        guard result == noErr, let made else { return false }
        var uid = name as CFString
        let chosen = withUnsafePointer(to: &uid) {
            AudioQueueSetProperty(made, kAudioQueueProperty_CurrentDevice, $0, UInt32(MemoryLayout<CFString>.size))
        }
        var ready = chosen == noErr
        for _ in 0..<3 where ready {
            var buffer: AudioQueueBufferRef?
            ready = AudioQueueAllocateBuffer(made, 6_400 * 4, &buffer) == noErr
            if let buffer { AudioQueueEnqueueBuffer(made, buffer, 0, nil) }
        }
        guard ready, AudioQueueStart(made, nil) == noErr else {
            AudioQueueDispose(made, true)
            return false
        }
        microphoneQueue = made
        return true
    }

    // The microphone then wakes this app about 12 times a second instead of about 90.
    // This setting belongs to this app only; other apps keep their own.
    private func askForBigPieces(_ name: String) {
        var uid = name as CFString
        var device = AudioDeviceID(kAudioObjectUnknown)
        var size = UInt32(MemoryLayout<AudioDeviceID>.size)
        var find = AudioObjectPropertyAddress(mSelector: kAudioHardwarePropertyTranslateUIDToDevice,
                                              mScope: kAudioObjectPropertyScopeGlobal,
                                              mElement: kAudioObjectPropertyElementMain)
        let found = withUnsafeMutablePointer(to: &uid) {
            AudioObjectGetPropertyData(AudioObjectID(kAudioObjectSystemObject), &find,
                                       UInt32(MemoryLayout<CFString>.size), $0, &size, &device)
        }
        guard found == noErr, device != kAudioObjectUnknown else { return }
        var frames: UInt32 = 4_096
        var buffer = AudioObjectPropertyAddress(mSelector: kAudioDevicePropertyBufferFrameSize,
                                                mScope: kAudioObjectPropertyScopeGlobal,
                                                mElement: kAudioObjectPropertyElementMain)
        AudioObjectSetPropertyData(device, &buffer, 0, nil, UInt32(MemoryLayout<UInt32>.size), &frames)
    }

    // Teaching: record one phrase, from now until you pause
    func record() {
        queue.async {
            self.turn += 1
            self.task?.cancel()
            self.task = nil
            self.busySince = nil
            self.clip = []
            self.speaking = false
            self.peak = -70
            self.recording = self.time
            self.lastLoud = self.time
        }
    }

    func stop() {
        queue.async {
            self.running = false
            self.recording = nil
            self.turn += 1
            self.task?.cancel()
            self.task = nil
            self.busySince = nil
            self.clip = []
            self.speaking = false
            if let source = self.microphoneQueue {
                AudioQueueStop(source, true)
                AudioQueueDispose(source, true)
                self.microphoneQueue = nil
            }
            if self.session.isRunning { self.session.stopRunning() }
        }
    }

    func captureOutput(_ output: AVCaptureOutput, didOutput sound: CMSampleBuffer,
                       from connection: AVCaptureConnection) {
        take(Self.samples(sound))
    }

    private func take(_ heard: [Float]) {
        guard running else { return }
        if rules.teaching ? recording != nil : !ignoring { clip += heard }
        filtered += Self.withoutHum(heard, &hum)
        // Tenths of a second, so one tiny bump does not count as speech
        while filtered.count >= 1_600 {
            let level = Self.loudness(Array(filtered.prefix(1_600)))
            filtered.removeFirst(1_600)
            time += 0.1
            measure(level)
        }
    }

    private func measure(_ level: Float) {
        // The quieter third of the last six seconds is the room itself, so any steady noise is ignored
        recent.append(level)
        if recent.count > 60 { recent.removeFirst() }
        let noise = recent.sorted()[Int(Double(recent.count) * 0.3)]
        room = noise
        var limit = max(-62, noise + 7)
        // You sit closest, so much quieter voices are not yours and cost nothing
        if !rules.teaching, let own = rules.loudness { limit = max(limit, min(own - 18, -30)) }
        if speaking || recording != nil {
            peak = max(peak, level)
            limit = max(limit, peak - 22)
        }
        let loud = level > limit
        if loud { lastLoud = time }

        if rules.teaching {  // only the Record button records here
            onHeard?(.level(min(max((level + 60) / 45, 0), 1)))
            guard let recording else { return }
            let passed = time - recording
            if passed > 5 || (peak > max(-55, noise + 10) && passed > 1.2 && time - lastLoud > 0.9) {
                self.recording = nil
                finishRecording()
            }
        } else if ignoring {
            guard time - lastLoud > 0.55 else { return }
            ignoring = false  // a pause, so the next sentence counts again
            clip = []
        } else if speaking {
            if !rules.voice.isEmpty, time - began > rules.longest {
                // A long sentence is not the phrase: no checks until the next pause
                speaking = false
                ignoring = true
                clip = []
            } else if time - lastLoud > 0.55 {
                speaking = false
                nonstop = 0
                finish()
            } else if clip.count > 16_000 * 4 {
                // Still going: check what there is, and keep the end in case the phrase is not over
                let end = Array(clip.suffix(25_600))
                nonstop += 1
                // In a long talk or music, save power and wait for a pause before checking again
                if nonstop <= 2 || rules.voice.isEmpty { finish() }
                clip = end
                peak -= 6
            }
        } else if loud {
            speaking = true
            began = time
            nonstop = 0
            peak = level
        } else if clip.count > 12_800 {
            clip.removeFirst(clip.count - 6_400)  // keep the moment before the first word
        }
    }

    private func finish() {
        let sound = clip
        clip = []
        if let busySince, Date().timeIntervalSince(busySince) > 5 {
            task?.cancel()
            self.busySince = nil
        }
        guard busySince == nil, let part = spokenPart(sound), part.seconds >= rules.shortest else { return }
        // After the shortcut, someone is at the keyboard, so the right words are enough
        if rules.voice.isEmpty { return recognize(part.sound, [], part.seconds) }
        guard let print = voiceCheck.voiceprint(part.sound) else {
            onHeard?(.ignored("The voice check did not work. Use the shortcut instead"))
            return
        }
        let same = VoiceCheck.similarity(print, rules.voice)
        guard same >= rules.closeEnough else {
            onHeard?(.ignored("Did not sound like you (\(Int(max(same, 0) * 100))%)"))
            return
        }
        recognize(part.sound, print, part.seconds)
    }

    // Your usual loudness, so quieter voices around you can be skipped
    private func remember(_ loudest: Float) {
        let before = UserDefaults.standard.object(forKey: "voiceLoudness") as? Float
        UserDefaults.standard.set(before.map { $0 * 0.6 + loudest * 0.4 } ?? loudest, forKey: "voiceLoudness")
    }

    // Removes rumble from fans, traffic and the desk before loudness is measured
    private static func withoutHum(_ sound: [Float], _ state: inout [Float]) -> [Float] {
        let keep: Float = 0.944  // about 150 Hz at 16 kHz, applied twice
        var (a, b, c, d) = (state[0], state[1], state[2], state[3])
        var clean = [Float](repeating: 0, count: sound.count)
        for i in sound.indices {
            b = keep * (b + sound[i] - a)
            a = sound[i]
            d = keep * (d + b - c)
            c = b
            clean[i] = d
        }
        state = [a, b, c, d]
        return clean
    }

    // The part with speech, with a little silence left on both sides
    private func spokenPart(_ sound: [Float]) -> (sound: [Float], seconds: Double, loudest: Float)? {
        let step = 320  // 20 ms
        guard sound.count > step else { return nil }
        var state: [Float] = [0, 0, 0, 0]
        let clean = Self.withoutHum(sound, &state)
        let levels = stride(from: 0, to: clean.count - step, by: step).map {
            Self.loudness(Array(clean[$0..<($0 + step)]))
        }
        guard let top = levels.max(),
              let first = levels.firstIndex(where: { $0 > top - 25 }),
              let last = levels.lastIndex(where: { $0 > top - 25 }) else { return nil }
        let from = max(first * step - 6_400, 0), to = min((last + 1) * step + 6_400, sound.count)
        return (Array(sound[from..<to]), Double((last - first + 1) * step) / 16_000, top)
    }

    // Cuts the recording down to the spoken part, then checks the words
    private func finishRecording() {
        let sound = clip
        clip = []
        guard let part = spokenPart(sound), part.loudest > -58 else {
            onHeard?(.note("I can't hear anything from \(microphone). Check it in System Settings, Sound, Input"))
            return
        }
        let spoken = part.sound, seconds = part.seconds
        guard seconds > 0.4 else {
            onHeard?(.note("That was too short. Click Record, then say the whole phrase"))
            return
        }
        guard let print = voiceCheck.voiceprint(spoken) else {
            onHeard?(.note("That recording could not be used. Click Record and try again"))
            return
        }
        remember(part.loudest)
        onHeard?(.checking)
        recognize(spoken, print, seconds)
    }

    // "locking" and "unlock" are other words, not a badly heard "lock"
    private static func otherForm(_ a: String, _ b: String) -> Bool {
        zip(a.split(separator: " "), b.split(separator: " ")).contains { x, y in
            abs(x.count - y.count) > 1 && min(x.count, y.count) > 2
                && (x.hasPrefix(y) || y.hasPrefix(x) || x.hasSuffix(y) || y.hasSuffix(x))
        }
    }

    // Named to the recognizer, so it does not turn "locking" into "lock"
    private static func otherForms(_ phrase: String) -> [String] {
        let parts = phrase.split(separator: " ").map(String.init)
        return parts.indices.filter { parts[$0].count > 3 && parts[$0] != "please" }.flatMap { i in
            [parts[i] + "ing", parts[i] + "ed", "un" + parts[i]].map { form in
                var other = parts
                other[i] = form
                return other.joined(separator: " ")
            }
        }
    }

    // How much mishearing is allowed: the same number of words, only one of them wrong,
    // that word at least half right, and three quarters of all letters right
    private static func sameWords(_ heard: String, _ wanted: String) -> Bool {
        let x = heard.split(separator: " ").map(String.init), y = wanted.split(separator: " ").map(String.init)
        guard x.count == y.count, !otherForm(heard, wanted) else { return false }
        let wrong = zip(x, y).filter { $0 != $1 }
        return wrong.count <= 1 && wrong.allSatisfy { alike($0, $1) >= 0.5 } && alike(heard, wanted) >= 0.75
    }

    // 1.0 means the same letters, so small mistakes by the recognizer are accepted
    static func alike(_ a: String, _ b: String) -> Double {
        let x = Array(a.filter { $0 != " " }), y = Array(b.filter { $0 != " " })
        guard !x.isEmpty, !y.isEmpty else { return 0 }
        var row = Array(0...y.count)
        for i in 1...x.count {
            var corner = row[0]
            row[0] = i
            for j in 1...y.count {
                let above = row[j]
                row[j] = min(above + 1, row[j - 1] + 1, corner + (x[i - 1] == y[j - 1] ? 0 : 1))
                corner = above
            }
        }
        return 1 - Double(row[y.count]) / Double(max(x.count, y.count))
    }

    private func recognize(_ sound: [Float], _ print: [Double], _ seconds: Double) {
        let padding = 4_800  // a little silence on both sides helps recognition
        let total = sound.count + padding * 2
        guard let format = AVAudioFormat(standardFormatWithSampleRate: 16_000, channels: 1),
              let buffer = AVAudioPCMBuffer(pcmFormat: format, frameCapacity: AVAudioFrameCount(total)),
              let target = buffer.floatChannelData?[0] else { return }
        buffer.frameLength = AVAudioFrameCount(total)
        for i in 0..<total { target[i] = 0 }
        // Make quiet recordings louder, so the words are easier to recognize
        let loudest = sound.reduce(Float(0.001)) { max($0, abs($1)) }
        let gain = min(max(0.6 / loudest, 1), 20)
        for i in sound.indices { target[padding + i] = sound[i] * gain }

        let request = SFSpeechAudioBufferRecognitionRequest()
        request.requiresOnDeviceRecognition = true
        request.shouldReportPartialResults = false
        request.contextualStrings = [rules.phrase] + rules.heardAs + Self.otherForms(rules.phrase)
        request.append(buffer)
        request.endAudio()
        busySince = Date()
        turn += 1
        let current = turn
        task = recognizer?.recognitionTask(with: request) { [weak self] result, error in
            guard let self, self.running, current == self.turn else { return }
            if let result, result.isFinal {
                self.busySince = nil
                // The recognizer may have heard the phrase but ranked another guess first
                let guesses = result.transcriptions.map { Self.words($0.formattedString) }
                let phrase = self.rules.phrase
                let wanted = [phrase] + self.rules.heardAs.filter { !$0.isEmpty && !Self.otherForm($0, phrase) }
                let best = Self.words(result.bestTranscription.formattedString)
                var text = best
                var match: Bool
                if !self.rules.teaching && !self.rules.voice.isEmpty {
                    // Listening all the time: only the phrase itself, not a sentence around it
                    match = wanted.contains { Self.sameWords(best, $0) }
                } else {
                    let exact = guesses.first { guess in wanted.contains { " \(guess) ".contains(" \($0) ") } }
                    if let exact { text = exact }
                    match = exact != nil || (!self.rules.teaching && wanted.contains { Self.sameWords(best, $0) })
                }
                if self.rules.teaching {
                    if match { text = phrase }
                    if !match, let near = guesses.max(by: { Self.alike($0, phrase) < Self.alike($1, phrase) }),
                       Self.alike(near, phrase) >= 0.6, near.contains(" "), !Self.otherForm(near, phrase) {
                        text = near
                        match = true
                    }
                    if text.isEmpty {
                        self.onHeard?(.note("I couldn't make out the words. Click Record and say it a little louder"))
                        return
                    }
                }
                self.onHeard?(.words(text, match: match, print: print, seconds: seconds))
            } else if let error {
                self.busySince = nil
                let message = error.localizedDescription
                if message.localizedCaseInsensitiveContains("dictation") {
                    self.onHeard?(.problem(message))
                } else if self.rules.teaching {
                    self.onHeard?(.note("I couldn't make out the words. Click Record and say it a little louder"))
                } else {
                    self.onHeard?(.ignored("Heard you, but could not make out the words"))
                }
            }
        }
    }

    // 0 is the loudest possible sound, -70 is silence
    private static func loudness(_ sound: [Float]) -> Float {
        guard !sound.isEmpty else { return -70 }
        var total: Float = 0
        for value in sound { total += value * value }
        return max(10 * log10(total / Float(sound.count) + 1e-10), -70)
    }

    private static func samples(_ sound: CMSampleBuffer) -> [Float] {
        guard let block = CMSampleBufferGetDataBuffer(sound) else { return [] }
        let size = CMBlockBufferGetDataLength(block)
        var raw = [Int16](repeating: 0, count: size / 2)
        guard CMBlockBufferCopyDataBytes(block, atOffset: 0, dataLength: raw.count * 2,
                                         destination: &raw) == kCMBlockBufferNoErr else { return [] }
        return raw.map { Float($0) / 32_768 }
    }
}

nonisolated enum Vault {
    static var query: [String: Any] {
        [kSecClass as String: kSecClassGenericPassword,
         kSecAttrService as String: "com.manavswarnkar.ConvenLock.v2"]
    }
    static func save(_ password: String) -> Bool {
        SecItemDelete(query as CFDictionary)
        var item = query
        item[kSecValueData as String] = Data(password.utf8)
        return SecItemAdd(item as CFDictionary, nil) == errSecSuccess
    }
    static func load() -> String? {
        var search = query
        search[kSecReturnData as String] = true
        var result: AnyObject?
        guard SecItemCopyMatching(search as CFDictionary, &result) == errSecSuccess,
              let data = result as? Data else { return nil }
        return String(data: data, encoding: .utf8)
    }
}

var screenIsLocked: Bool {
    let info = CGSessionCopyCurrentDictionary() as? [String: Any]
    return info?["CGSSessionScreenIsLocked"] as? Bool ?? false
}

enum Phase { case live, pick, saved }

struct Activity: Codable, Identifiable {
    var id = UUID()
    var date = Date()
    let good: Bool
    let title: String
    let detail: String
    var time: String { date.formatted(date: .abbreviated, time: .shortened) }
    // One short line for the menu bar
    var short: String {
        let what = title.hasPrefix("Unlocked with password") ? "Unlocked with password"
            : title.hasPrefix("Unlocked") ? "Unlocked with face"
            : title.hasPrefix("Locked") ? "Locked by voice"
            : title.hasPrefix("Phrase") ? "Not your voice" : title
        return what + ", " + date.formatted(date: .omitted, time: .shortened)
    }
}

// A six-digit PIN that keeps other people out of the settings.
// A forgotten PIN is reset with Touch ID or the Mac password.
enum CodeLock {
    private static var asking = false
    static var purpose = "open ConvenLock"  // what a wrong PIN was typed for
    private static let store = UserDefaults.standard

    static var isSet: Bool { store.data(forKey: "codeHash") != nil }

    static func remove() {
        for key in ["codeHash", "codeSalt", "codeMisses", "codeWait"] { store.removeObject(forKey: key) }
        Helper.update()
        Monitor.shared.objectWillChange.send()
    }

    // true when the code is right, or when there is no code
    static func ask(_ reason: String) -> Bool {
        guard isSet else { return true }
        guard !asking else { return false }
        asking = true
        defer { asking = false }
        purpose = reason.hasPrefix("To ") ? String(reason.dropFirst(3)) : reason
        var note = reason
        while true {
            switch prompt("Enter your ConvenLock PIN", note, ["OK", "Cancel", "Forgot PIN?"], submits: true) {
            case (.alertFirstButtonReturn, let code):
                guard let problem = check(code) else { return true }
                note = problem
            case (.alertThirdButtonReturn, _):
                guard ownerConfirms() else { continue }
                remove()
                Monitor.shared.status = "PIN removed. Set a new one in PIN & Settings"
                return true
            default:
                return false
            }
        }
    }

    // nil when the PIN is right, or what to tell the person
    static func check(_ code: String) -> String? {
        let wait = store.double(forKey: "codeWait") - Date().timeIntervalSince1970
        if wait > 0 { return "Too many wrong PINs. Wait \(Int(wait.rounded(.up))) seconds, then try again." }
        if hash(code) == store.data(forKey: "codeHash") {
            store.removeObject(forKey: "codeMisses")
            return nil
        }
        NSSound.beep()
        let misses = store.integer(forKey: "codeMisses") + 1
        store.set(misses % 5, forKey: "codeMisses")
        if misses == 3 { Monitor.shared.caught("Typed a wrong PIN 3 times to \(purpose)", always: true) }
        if misses >= 5 {
            store.set(Date().timeIntervalSince1970 + 30, forKey: "codeWait")
            return "Too many wrong PINs. Wait 30 seconds, then try again."
        }
        return "That PIN is wrong. Try again."
    }

    static func choose() {
        guard ask("To change the PIN"), !asking else { return }
        asking = true
        defer { asking = false }
        var note = "Choose six numbers. Click the eye to see them. ConvenLock asks for them before it opens, turns off or quits."
        while true {
            let (answer, code) = prompt("Choose a 6-digit PIN", note, ["Next", "Cancel"])
            guard answer == .alertFirstButtonReturn else { return }
            guard code.count == 6 else {
                note = "The PIN needs exactly six numbers."
                continue
            }
            let (second, again) = prompt("Type the PIN again", "To make sure it is right.", ["Save", "Cancel"])
            guard second == .alertFirstButtonReturn else { return }
            guard again == code else {
                note = "The two PINs were different. Choose it again."
                continue
            }
            remove()
            store.set(Data((0..<16).map { _ in UInt8.random(in: 0...255) }), forKey: "codeSalt")
            store.set(hash(code), forKey: "codeHash")
            Helper.update()
            Monitor.shared.status = "PIN saved"
            HintPanel.post(.pin)
            return
        }
    }

    private static func hash(_ code: String) -> Data {
        var value = (store.data(forKey: "codeSalt") ?? Data()) + Data(code.utf8)
        for _ in 0..<20_000 { value = Data(SHA256.hash(data: value)) }
        return value
    }

    // Touch ID or the Mac password
    private static func ownerConfirms() -> Bool {
        final class Answer: @unchecked Sendable { var value: Bool? }
        let answer = Answer()
        LAContext().evaluatePolicy(.deviceOwnerAuthentication, localizedReason: "reset your ConvenLock PIN") { yes, _ in
            answer.value = yes
        }
        while answer.value == nil { RunLoop.current.run(mode: .default, before: Date().addingTimeInterval(0.1)) }
        return answer.value == true
    }

    private static func prompt(_ title: String, _ text: String, _ buttons: [String],
                               submits: Bool = false) -> (NSApplication.ModalResponse, String) {
        let alert = NSAlert()
        alert.messageText = title
        alert.informativeText = text
        buttons.forEach { alert.addButton(withTitle: $0) }
        let box = PeekField(width: 170, height: 30, size: 20, digits: true, submits: submits)
        alert.accessoryView = box
        alert.layout()
        alert.window.initialFirstResponder = box.field
        NSApp.activate(ignoringOtherApps: true)
        let answer = alert.runModal()
        return (answer, box.text)
    }
}

// A password box that hides what you type, with an eye button to show it
final class PeekField: NSView, NSTextFieldDelegate {
    private let secret = NSSecureTextField()
    private let plain = NSTextField()
    private let eye = NSButton()
    private let digits: Bool
    private let submits: Bool  // continues by itself after the sixth number
    var field: NSTextField { plain.isHidden ? secret : plain }
    var text: String { field.stringValue }

    init(width: CGFloat, height: CGFloat, size: CGFloat, digits: Bool = false, submits: Bool = false) {
        self.digits = digits
        self.submits = submits
        super.init(frame: NSRect(x: 0, y: 0, width: width, height: height))
        for box in [secret, plain] {
            box.frame = NSRect(x: 0, y: 0, width: width - 34, height: height)
            box.font = .systemFont(ofSize: size)
            box.alignment = digits ? .center : .natural
            box.usesSingleLineMode = true
            box.cell?.isScrollable = true
            box.delegate = self
            addSubview(box)
        }
        plain.isHidden = true
        plain.isAutomaticTextCompletionEnabled = false
        eye.frame = NSRect(x: width - 30, y: 0, width: 30, height: height)
        eye.isBordered = false
        eye.imagePosition = .imageOnly
        eye.refusesFirstResponder = true
        eye.target = self
        eye.action = #selector(peek)
        addSubview(eye)
        drawEye()
    }

    required init?(coder: NSCoder) { fatalError("not used") }

    private func drawEye() {
        let label = plain.isHidden ? "Show" : "Hide"
        eye.image = NSImage(systemSymbolName: plain.isHidden ? "eye" : "eye.slash", accessibilityDescription: label)
        eye.toolTip = label
    }

    @objc private func peek() {
        let typed = text
        plain.isHidden.toggle()
        secret.isHidden = !plain.isHidden
        field.stringValue = typed
        (plain.isHidden ? plain : secret).stringValue = ""
        drawEye()
        window?.makeFirstResponder(field)
        guard let editor = field.currentEditor() as? NSTextView else { return }
        editor.selectedRange = NSRange(location: (typed as NSString).length, length: 0)
        if !plain.isHidden {
            // macOS must not change what was typed
            editor.isAutomaticQuoteSubstitutionEnabled = false
            editor.isAutomaticDashSubstitutionEnabled = false
            editor.isAutomaticTextReplacementEnabled = false
            editor.isAutomaticSpellingCorrectionEnabled = false
            editor.isContinuousSpellCheckingEnabled = false
        }
    }

    func controlTextDidChange(_ note: Notification) {
        guard digits else { return }
        let numbers = String(text.filter { ("0"..."9").contains($0) }.prefix(6))
        if numbers != text { field.stringValue = numbers }
        if submits && numbers.count == 6 { NSApp.stopModal(withCode: .alertFirstButtonReturn) }
    }
}

// Asks GitHub once a day whether a newer version has been released. Nothing is installed by itself.
final class Updates: ObservableObject {
    static let shared = Updates()
    static let page = URL(string: "https://github.com/JOYYBOYY56/ConvenLock/releases/latest")!
    private static let source = URL(string: "https://api.github.com/repos/JOYYBOYY56/ConvenLock/releases/latest")!
    @Published private(set) var newest: String?
    @Published private(set) var on = UserDefaults.standard.object(forKey: "checkUpdates") as? Bool ?? true
    private var daily: NSBackgroundActivityScheduler?

    static var current: String {
        Bundle.main.object(forInfoDictionaryKey: "CFBundleShortVersionString") as? String ?? "0"
    }

    func start() {
        note(UserDefaults.standard.string(forKey: "newestVersion"))
        daily?.invalidate()
        daily = nil
        guard on else { return }
        if Date().timeIntervalSince1970 - UserDefaults.standard.double(forKey: "lastUpdateCheck") > 72_000 { check() }
        // macOS picks a cheap moment for this, about once a day
        let plan = NSBackgroundActivityScheduler(identifier: "com.manavswarnkar.ConvenLock.updates")
        plan.repeats = true
        plan.interval = 86_400
        plan.tolerance = 14_400
        plan.schedule { finished in
            Task { @MainActor in Updates.shared.check() }
            finished(.finished)
        }
        daily = plan
    }

    func set(_ value: Bool) {
        on = value
        UserDefaults.standard.set(value, forKey: "checkUpdates")
        start()
    }

    func check(asked: Bool = false) {
        struct Release: Decodable { let tag_name: String }
        Task {
            let request = URLRequest(url: Self.source, cachePolicy: .reloadIgnoringLocalCacheData, timeoutInterval: 20)
            guard let (data, _) = try? await URLSession.shared.data(for: request),
                  let release = try? JSONDecoder().decode(Release.self, from: data) else {
                if asked { Monitor.shared.status = "Could not reach GitHub. Try again later" }
                return
            }
            let version = release.tag_name.hasPrefix("v") ? String(release.tag_name.dropFirst()) : release.tag_name
            UserDefaults.standard.set(Date().timeIntervalSince1970, forKey: "lastUpdateCheck")
            UserDefaults.standard.set(version, forKey: "newestVersion")
            note(version)
            if asked, newest == nil { Monitor.shared.status = "You have the newest version" }
        }
    }

    private func note(_ version: String?) {
        guard let version else { return }
        newest = version.compare(Self.current, options: .numeric) == .orderedDescending ? version : nil
    }

    func openPage() { NSWorkspace.shared.open(Self.page) }
}

// Worked out once by hand, so showing them costs nothing. Percent of a full battery in 10 hours,
// for a 14-inch MacBook Pro with about 70 Wh: energy used / 70 Wh.
enum Estimate {
    static let quiet = 1.4     // microphone on: 0.1 W for 10 hours = 1 Wh
    static let voices = 0.9    // about 10 voice checks a minute = 0.6 Wh
    static let mac = 0.2       // 20 unlocks, camera on for 8 s each = 0.13 Wh
    static let apps = 0.1      // 30 locked apps opened, camera on for 3 s each = 0.08 Wh
    static let waiting = 0.02  // App Lock and the helper only wait

    static func total(_ always: Bool) -> Double { (always ? quiet + voices : 0) + mac + apps + waiting }
    static func text(_ value: Double) -> String { value < 0.1 ? "under 0.1%" : String(format: "%.1f%%", value) }
}

// Locks chosen apps. macOS tells it when an app comes to the front, so it costs nothing until then,
// and the camera runs only while a locked app is waiting to be opened.
final class AppGuard: ObservableObject {
    static let shared = AppGuard()
    @Published private(set) var apps = UserDefaults.standard.stringArray(forKey: "lockedApps") ?? []
    @Published var note = ""
    @Published private(set) var looking = false
    private(set) var target: NSRunningApplication?
    private var allowed: Set<String> = []        // unlocked for now
    private var leftAt: [String: Date] = [:]  // when an unlocked app went to the background
    private var panels: [NSPanel] = []
    private var attempt = 0

    func start() {
        let center = NSWorkspace.shared.notificationCenter
        func on(_ name: Notification.Name, _ act: @escaping @MainActor (NSRunningApplication) -> Void) {
            center.addObserver(forName: name, object: nil, queue: .main) { note in
                guard let app = note.userInfo?[NSWorkspace.applicationUserInfoKey] as? NSRunningApplication else { return }
                MainActor.assumeIsolated { act(app) }
            }
        }
        on(NSWorkspace.didActivateApplicationNotification) { [weak self] in self?.opened($0) }
        on(NSWorkspace.didDeactivateApplicationNotification) { [weak self] in
            if let id = $0.bundleIdentifier { self?.leftAt[id] = Date() }
        }
        on(NSWorkspace.didTerminateApplicationNotification) { [weak self] in
            guard let self, let id = $0.bundleIdentifier else { return }
            self.allowed.remove(id)
            if self.target?.processIdentifier == $0.processIdentifier { self.close() }
        }
        checkFront()
    }

    static func name(_ id: String) -> String {
        guard let url = NSWorkspace.shared.urlForApplication(withBundleIdentifier: id) else { return id }
        return FileManager.default.displayName(atPath: url.path).replacingOccurrences(of: ".app", with: "")
    }

    static func icon(_ id: String) -> NSImage {
        let url = NSWorkspace.shared.urlForApplication(withBundleIdentifier: id)
        return url.map { NSWorkspace.shared.icon(forFile: $0.path) } ?? NSImage()
    }

    // Websites saved as apps by Safari, Chrome or Brave live in the person's own Applications folder
    static let webApps = FileManager.default.homeDirectoryForCurrentUser.appendingPathComponent("Applications")

    func addApps(from folder: URL = URL(fileURLWithPath: "/Applications")) {
        if !CodeLock.isSet { CodeLock.choose() }  // the PIN is the way in when the camera fails
        guard CodeLock.isSet else {
            Monitor.shared.status = "App Lock needs a PIN first"
            return
        }
        let panel = NSOpenPanel()
        panel.message = "Choose the apps to lock"
        panel.prompt = "Lock"
        panel.directoryURL = folder
        panel.allowedContentTypes = [.applicationBundle]
        panel.allowsMultipleSelection = true
        guard panel.runModal() == .OK else { return }
        let never = [Bundle.main.bundleIdentifier, "com.apple.finder"]
        for id in panel.urls.compactMap({ Bundle(url: $0)?.bundleIdentifier })
        where !never.contains(id) && !apps.contains(id) { apps.append(id) }
        UserDefaults.standard.set(apps, forKey: "lockedApps")
        if !apps.isEmpty, !UserDefaults.standard.bool(forKey: "toldAppLock") {
            UserDefaults.standard.set(true, forKey: "toldAppLock")
            HintPanel.post(.appLock)
        }
    }

    func removeApp(_ id: String) {
        guard CodeLock.ask("To unlock \(Self.name(id)) for good") else { return }
        apps.removeAll { $0 == id }
        UserDefaults.standard.set(apps, forKey: "lockedApps")
    }

    func forget() {
        apps = []
        UserDefaults.standard.removeObject(forKey: "lockedApps")
    }

    func lockAgain() {
        allowed = []
        checkFront()
    }

    private func checkFront() {
        if let front = NSWorkspace.shared.frontmostApplication { opened(front) }
    }

    private func opened(_ app: NSRunningApplication) {
        guard Monitor.shared.enabled, !screenIsLocked, let id = app.bundleIdentifier, apps.contains(id) else { return }
        if allowed.contains(id) {
            guard let left = leftAt[id], Date().timeIntervalSince(left) > 300 else { return }
            allowed.remove(id)
        }
        if target?.processIdentifier != app.processIdentifier || panels.isEmpty {
            close()
            target = app
            cover()
            lookForOwner()
        }
        NSApp.activate(ignoringOtherApps: true)
        panels.first?.makeKeyAndOrderFront(nil)
        app.hide()
    }

    // One panel on each screen, above every other window and the menu bar
    private func cover() {
        let main = NSScreen.main ?? NSScreen.screens.first
        for screen in NSScreen.screens.sorted(by: { a, b in a == main && b != main }) {
            let panel = CoverPanel(contentRect: screen.frame, styleMask: [.borderless], backing: .buffered, defer: false)
            panel.isReleasedWhenClosed = false
            panel.hidesOnDeactivate = false
            panel.level = NSWindow.Level(rawValue: NSWindow.Level.statusBar.rawValue + 1)
            panel.collectionBehavior = [.canJoinAllSpaces, .fullScreenAuxiliary, .stationary]
            panel.backgroundColor = .black
            panel.contentView = panels.isEmpty ? NSHostingView(rootView: CoverView(guardian: self)) : NSView()
            panel.setFrame(screen.frame, display: true)
            panel.orderFrontRegardless()
            panels.append(panel)
        }
    }

    func lookForOwner() {
        attempt += 1
        let current = attempt
        note = ""
        looking = Monitor.shared.checkOwner { [weak self] yes in
            guard let self, self.attempt == current, self.target != nil else { return }
            self.looking = false
            if yes { return self.letIn() }
            self.note = "That did not match. Try again or use your PIN."
            Monitor.shared.caught("Tried to open \(Self.name(self.target?.bundleIdentifier ?? ""))", always: false)
        }
        if !looking { note = "Face unlock is not ready. Use your PIN." }
    }

    func tryCode(_ code: String) {
        guard CodeLock.isSet else {
            note = "No PIN is set. Click Cancel, then set one in ConvenLock."
            return
        }
        CodeLock.purpose = "open \(Self.name(target?.bundleIdentifier ?? ""))"
        if let problem = CodeLock.check(code) { note = problem } else { letIn() }
    }

    private func letIn() {
        guard let app = target, let id = app.bundleIdentifier else { return close() }
        allowed.insert(id)
        leftAt[id] = nil
        close()
        app.unhide()
        NSApp.yieldActivation(to: app)
        app.activate(from: .current, options: [.activateAllWindows])
    }

    func cancel() {
        let app = target
        close()
        app?.hide()
        // A full-screen app cannot be hidden, so go back to the desktop instead
        NSWorkspace.shared.runningApplications.first { $0.bundleIdentifier == "com.apple.finder" }.map {
            NSApp.yieldActivation(to: $0)
            $0.activate(from: .current, options: [])
        }
    }

    func close() {
        attempt += 1
        if looking { Monitor.shared.stopChecking() }
        looking = false
        target = nil
        note = ""
        panels.forEach { $0.orderOut(nil) }
        panels = []
    }
}

// Photos of people who tried to get in. They stay in ConvenLock's own folder on this Mac.
struct Intruder: Codable, Identifiable {
    var id = UUID()
    var date = Date()
    let what: String
    var kept = false
    var ends: Date { date.addingTimeInterval(24 * 3600) }
}

final class Intruders: ObservableObject {
    static let shared = Intruders()
    @Published private(set) var list: [Intruder]
    @Published private(set) var on = UserDefaults.standard.bool(forKey: "intruderPhotos")
    private var pictures: [UUID: NSImage] = [:]
    private var cleaner: Timer?
    private let folder = URL.applicationSupportDirectory.appendingPathComponent("ConvenLock/Photos")

    private init() {
        let data = UserDefaults.standard.data(forKey: "intruders")
        list = data.flatMap { try? JSONDecoder().decode([Intruder].self, from: $0) } ?? []
        clean()
    }

    func set(_ value: Bool) {
        on = value
        UserDefaults.standard.set(value, forKey: "intruderPhotos")
    }

    private func file(_ id: UUID) -> URL { folder.appendingPathComponent("\(id.uuidString).jpg") }

    func picture(_ id: UUID) -> NSImage? {
        if let ready = pictures[id] { return ready }
        let image = NSImage(contentsOf: file(id))
        pictures[id] = image
        return image
    }

    // Small enough that a photo takes about as much space as a short message
    func add(_ image: CGImage, _ what: String) -> Bool {
        let width = 640, height = 640 * image.height / max(image.width, 1)
        guard let canvas = CGContext(data: nil, width: width, height: height, bitsPerComponent: 8, bytesPerRow: 0,
                                     space: CGColorSpaceCreateDeviceRGB(),
                                     bitmapInfo: CGImageAlphaInfo.noneSkipLast.rawValue) else { return false }
        canvas.draw(image, in: CGRect(x: 0, y: 0, width: width, height: height))
        let item = Intruder(what: what)
        let files = FileManager.default
        try? files.createDirectory(at: folder, withIntermediateDirectories: true, attributes: [.posixPermissions: 0o700])
        guard let small = canvas.makeImage(),
              let data = NSBitmapImageRep(cgImage: small).representation(using: .jpeg, properties: [.compressionFactor: 0.7]),
              files.createFile(atPath: file(item.id).path, contents: data, attributes: [.posixPermissions: 0o600])
        else { return false }
        list.insert(item, at: 0)
        // Never more than 20 that nobody saved
        for old in list.filter({ !$0.kept }).dropFirst(20) { delete(old.id) }
        clean()
        return true
    }

    func keep(_ id: UUID) {
        guard let i = list.firstIndex(where: { $0.id == id }) else { return }
        list[i].kept = true
        clean()
    }

    func delete(_ id: UUID) {
        try? FileManager.default.removeItem(at: file(id))
        pictures[id] = nil
        list.removeAll { $0.id == id }
        store()
    }

    func deleteAll() {
        list.map(\.id).forEach(delete)
        try? FileManager.default.removeItem(at: folder)
    }

    private func store() {
        UserDefaults.standard.set(try? JSONEncoder().encode(list), forKey: "intruders")
    }

    // Deletes photos older than 24 hours, then waits for the next one to get that old
    private func clean() {
        for old in list where !old.kept && old.ends <= Date() { delete(old.id) }
        store()
        cleaner?.invalidate()
        cleaner = nil
        guard let next = list.filter({ !$0.kept }).map(\.ends).min() else { return }
        let timer = Timer(fire: next.addingTimeInterval(1), interval: 0, repeats: false) { [weak self] _ in
            MainActor.assumeIsolated { self?.clean() }
        }
        timer.tolerance = 60
        RunLoop.main.add(timer, forMode: .common)
        cleaner = timer
    }
}

// One photo on the Home tab, with what happened and when
struct IntruderRow: View {
    let item: Intruder
    @State private var large = false

    var body: some View {
        HStack(spacing: 12) {
            if let image = Intruders.shared.picture(item.id) {
                Button { large = true } label: {
                    Image(nsImage: image).resizable().scaledToFill().frame(width: 84, height: 60)
                        .clipShape(RoundedRectangle(cornerRadius: 8))
                }
                .buttonStyle(.plain)
                .accessibilityLabel("Show the photo larger")
                .popover(isPresented: $large) {
                    Image(nsImage: image).resizable().scaledToFit().frame(width: 460).padding(10)
                }
            }
            VStack(alignment: .leading, spacing: 2) {
                Text(item.what).font(.headline).fixedSize(horizontal: false, vertical: true)
                Text(item.date.formatted(date: .abbreviated, time: .shortened)).font(.callout).foregroundStyle(.secondary)
                Text(item.kept ? "Saved" : "Deletes \(item.ends.formatted(.relative(presentation: .named)))")
                    .font(.caption).foregroundStyle(item.kept ? Color.green : Color.secondary)
            }
            Spacer(minLength: 8)
            VStack(spacing: 6) {
                if !item.kept { Button("Save") { Intruders.shared.keep(item.id) }.buttonStyle(.borderedProminent) }
                Button("Delete") { Intruders.shared.delete(item.id) }
            }
        }
        .padding(.vertical, 4)
    }
}

final class CoverPanel: NSPanel {
    override var canBecomeKey: Bool { true }
    override var canBecomeMain: Bool { true }
}

struct CoverView: View {
    @ObservedObject var guardian: AppGuard
    @State private var code = ""
    @State private var seen = false
    @FocusState private var typing: Bool

    var body: some View {
        let id = guardian.target?.bundleIdentifier ?? ""
        VStack(spacing: 16) {
            Image(nsImage: AppGuard.icon(id)).resizable().frame(width: 96, height: 96)
            Text("\(AppGuard.name(id)) is locked").font(.largeTitle.bold())
            if guardian.looking {
                Label(Monitor.shared.handsWanted == 0 ? "Look at the camera" : "Look at the camera and hold your gesture",
                      systemImage: "faceid").font(.title3)
            } else {
                Button("Try Face Again") { guardian.lookForOwner() }.controlSize(.large)
            }
            Group {
                if seen { TextField("6-digit PIN", text: $code) } else { SecureField("6-digit PIN", text: $code) }
            }
                .textFieldStyle(.roundedBorder).multilineTextAlignment(.center)
                .font(.title2).frame(width: 180).focused($typing)
                .overlay(alignment: .trailing) {
                    Button {
                        seen.toggle()
                        DispatchQueue.main.async { typing = true }
                    } label: { Image(systemName: seen ? "eye.slash" : "eye").frame(width: 28, height: 28) }
                        .buttonStyle(.plain)
                        .accessibilityLabel(seen ? "Hide PIN" : "Show PIN")
                        .offset(x: 34)
                }
                .onChange(of: code) {
                    let digits = String(code.filter { ("0"..."9").contains($0) }.prefix(6))
                    if digits != code { code = digits }
                    if digits.count == 6 {
                        code = ""
                        guardian.tryCode(digits)
                    }
                }
            Text(guardian.note).foregroundStyle(.orange).frame(minHeight: 20)
            Button("Cancel") { guardian.cancel() }.keyboardShortcut(.cancelAction).controlSize(.large)
        }
        .foregroundStyle(.white)
        .frame(maxWidth: .infinity, maxHeight: .infinity)
        .background(Color.black)
        .environment(\.colorScheme, .dark)
        .onAppear { typing = true }
    }
}

// A keyboard shortcut that works in every app. macOS needs no permission for it.
final class Shortcut {
    static let shared = Shortcut()
    static let choices: [(name: String, key: Int)] = [
        ("Control + Option + V", kVK_ANSI_V), ("Control + Option + L", kVK_ANSI_L),
        ("Control + Option + K", kVK_ANSI_K), ("Control + Option + M", kVK_ANSI_M)]
    private var registered: EventHotKeyRef?
    private var handler: EventHandlerRef?

    // nil turns the shortcut off
    @discardableResult func use(_ key: Int?) -> Bool {
        if let registered { UnregisterEventHotKey(registered) }
        registered = nil
        guard let key else { return true }
        if handler == nil {
            var pressed = EventTypeSpec(eventClass: OSType(kEventClassKeyboard),
                                        eventKind: UInt32(kEventHotKeyPressed))
            InstallEventHandler(GetApplicationEventTarget(), { _, _, _ in
                DispatchQueue.main.async { MainActor.assumeIsolated { Monitor.shared.summon() } }
                return noErr
            }, 1, &pressed, nil, &handler)
        }
        let id = EventHotKeyID(signature: OSType(0x434C_4F4B), id: 1)
        return RegisterEventHotKey(UInt32(key), UInt32(controlKey | optionKey), id,
                                   GetApplicationEventTarget(), 0, &registered) == noErr
    }
}

final class Monitor: ObservableObject {
    static let shared = Monitor()
    @Published var enabled = !UserDefaults.standard.bool(forKey: "disabled")
    @Published var atLogin = SMAppService.mainApp.status == .enabled
    @Published var status = "Ready"
    @Published var voice = UserDefaults.standard.bool(forKey: "voice")
    @Published var phrase = Monitor.firstPhrase()
    @Published var heard = ""
    @Published var activity: [Activity] = Monitor.loadActivity()
    @Published var voiceSamples: [[Double]] = (UserDefaults.standard.array(forKey: "voiceprints") as? [[Double]] ?? [])
        .filter { VoiceCheck.usable($0) }
    @Published var lesson: [[Double]]?  // samples collected while teaching a voice
    @Published var lessonNote = ""
    @Published var level: Float = 0
    @Published var teaching = false  // the voice window is showing
    @Published var pauseOnBattery = UserDefaults.standard.bool(forKey: "pauseOnBattery")
    @Published var screenAsleep = false
    @Published var handsWanted = Monitor.loadHands()
    @Published var live: Seen?
    @Published var shots = 0
    @Published var note = ""
    static let shotsNeeded = 12
    private var lessonSeconds: [Double] = []
    private var lessonWords: [String] = []
    private var lessonRetries = 0
    private var recordingID = 0
    @Published var lastSound = "Nothing yet"
    // Off: the microphone is used only from the shortcut until the Mac locks
    @Published var alwaysListen = UserDefaults.standard.object(forKey: "alwaysListen") as? Bool ?? true
    @Published var shortcut = UserDefaults.standard.object(forKey: "shortcut") as? Int ?? kVK_ANSI_V
    @Published private(set) var summoned = false
    private var summonID = 0
    @Published var lastMatched = false  // those words were the lock phrase
    @Published var lastWords = ""  // your last words, written out; kept only until the app quits
    enum Recording { case ready, listening, checking }
    @Published var recordingNow = Recording.ready
    private var captureStarted = Date.distantPast
    private var captureID = 0
    private var readySince: Date?
    private var lastReady = Date.distantPast
    private var autoAfter = Date.distantPast
    private var powerTimer: Timer?
    static let lessons = 5

    // What the camera saw during this lock, to explain a failed unlock
    private struct Look {
        var frames = 0, hands = 0, needed = 1
        var face: Double?
        var gesture: Double?
    }
    private var seenSoFar = Look()
    private var typedAt: Date?
    private var attempts = 0
    private var lockedAt = Date.distantPast
    private let listener = PhraseListener()
    private var isLocked = screenIsLocked
    @Published var auto = UserDefaults.standard.bool(forKey: "auto")
    @Published var phase = Phase.live
    @Published var countdown = 0
    @Published var picture: CGImage?
    @Published var shot: Seen?
    @Published var face = 0
    @Published var hands: Set<Int> = []

    private let camera = Camera()
    @Published private var password: String?  // read once, kept in memory
    @Published private var passwordRead = false
    private var burst: [Seen] = []
    private var collecting = false
    private var run = 0
    private var cameraOn = false
    private var streak = 0
    private var timer: Timer?
    private var window: NSWindow?

    init() {
        // In the background, because macOS may stop here to ask about the keychain
        Task.detached {
            // Still waiting after a second means macOS is asking, so show what to click
            let hint = Task {
                try await Task.sleep(for: .seconds(1))
                HintPanel.post(.keychain)
            }
            let saved = Vault.load()
            hint.cancel()
            HintPanel.post(nil)
            await MainActor.run { [weak self] in
                guard let self else { return }
                if self.password == nil { self.password = saved }
                self.passwordRead = true
            }
        }
        let center = DistributedNotificationCenter.default()
        center.addObserver(forName: .init("com.apple.screenIsLocked"), object: nil, queue: .main) { [weak self] _ in
            MainActor.assumeIsolated {
                self?.isLocked = true
                self?.lockedAt = Date()
                self?.missedLooks = 0
                self?.updateVoice()
                self?.locked()
            }
        }
        center.addObserver(forName: .init("com.apple.screenIsUnlocked"), object: nil, queue: .main) { [weak self] _ in
            MainActor.assumeIsolated {
                self?.isLocked = false
                let byFace = self?.typedAt.map { Date().timeIntervalSince($0) < 6 } ?? false
                self?.logUnlock()
                self?.unlocked()
                self?.updateVoice()
                if !byFace { AppGuard.shared.lockAgain() }  // someone else may know the password
            }
        }
        NSWorkspace.shared.notificationCenter.addObserver(
            forName: NSWorkspace.screensDidWakeNotification, object: nil, queue: .main) { [weak self] _ in
            MainActor.assumeIsolated {
                self?.screenAsleep = false
                self?.updateVoice()
                self?.watchForReturn()
                self?.look()
            }
        }
        NSWorkspace.shared.notificationCenter.addObserver(
            forName: NSWorkspace.screensDidSleepNotification, object: nil, queue: .main) { [weak self] _ in
            MainActor.assumeIsolated {
                self?.screenAsleep = true
                self?.updateVoice()
                self?.timer?.invalidate()
                if self?.isLocked == true { self?.stopCamera() }
            }
        }
        NotificationCenter.default.addObserver(
            forName: .NSProcessInfoPowerStateDidChange, object: nil, queue: .main) { [weak self] _ in
            MainActor.assumeIsolated { self?.updateVoice() }
        }
        updateVoice()
        updateShortcut()
    }

    // MARK: Shortcut
    var shortcutName: String { Shortcut.choices.first { $0.key == shortcut }?.name ?? "" }

    var howToLock: String {
        alwaysListen ? "Say \u{201C}\(phrase)\u{201D}, with a short pause before and after it."
            : "Press \(shortcutName), then say \u{201C}\(phrase)\u{201D}. Press it again to cancel. It turns off when the Mac locks."
    }

    private func updateShortcut() {
        if !Shortcut.shared.use(voice && !alwaysListen ? shortcut : nil) {
            status = "Another app uses \(shortcutName). Choose a different shortcut"
        }
    }

    func setAlwaysListen(_ on: Bool) {
        alwaysListen = on
        UserDefaults.standard.set(on, forKey: "alwaysListen")
        endSummon()
        updateShortcut()
    }

    func setShortcut(_ key: Int) {
        shortcut = key
        UserDefaults.standard.set(key, forKey: "shortcut")
        updateShortcut()
    }

    // Pressed once: listen until the Mac locks. Pressed again: stop.
    func summon() {
        guard enabled, voice, !alwaysListen, !voiceSamples.isEmpty, lesson == nil, !isLocked else { return }
        guard PhraseListener.allowed else {
            AppDelegate.shared?.showWindow()
            return
        }
        if summoned { return endSummon() }
        summoned = true
        summonID += 1
        let id = summonID
        updateVoice()
        if AppDelegate.shared?.windowIsOpen == true { HintPanel.post(.speak) }  // never over other apps
        Task {
            // Only the message goes away; listening goes on until the Mac locks
            try? await Task.sleep(for: .seconds(5))
            if id == summonID, summoned { HintPanel.post(nil) }
        }
    }

    private func endSummon() {
        guard summoned else { return updateVoice() }
        summoned = false
        updateVoice()
        HintPanel.post(nil)
    }

    // MARK: Permissions
    struct Need: Identifiable {
        let id: String
        let title: String
        let detail: String
        let button: String
        let action: () -> Void
    }

    @Published var guiding = !UserDefaults.standard.bool(forKey: "guided")
    var hasPassword: Bool { password != nil }
    var canType: Bool { AXIsProcessTrusted() }

    func allowTyping() {
        if !AXIsProcessTrustedWithOptions(["AXTrustedCheckOptionPrompt": true] as CFDictionary) {
            HintPanel.post(.accessibility)
        }
    }

    func finishGuide() {
        guiding = false
        UserDefaults.standard.set(true, forKey: "guided")
        if !atLogin { HintPanel.post(.login) }
    }

    var hasFace: Bool { UserDefaults.standard.array(forKey: "faces2") != nil }

    // Only what is still missing for the features that are switched on
    var needs: [Need] {
        var list: [Need] = []
        if auto && hasFace {
            if password == nil && passwordRead {
                list.append(Need(id: "password", title: "Save your Mac password",
                                 detail: "ConvenLock types it for you when it recognizes you.",
                                 button: "Save…") { self.savePassword() })
            }
            if !AXIsProcessTrusted() {
                list.append(Need(id: "typing", title: "Allow ConvenLock to unlock your Mac",
                                 detail: "Turn on ConvenLock in the list that opens. You do this once.",
                                 button: "Allow…") { self.allowTyping() })
            }
            if AVCaptureDevice.authorizationStatus(for: .video) != .authorized {
                list.append(Need(id: "camera", title: "Allow the camera",
                                 detail: "It is used to see your face.", button: "Allow…") { self.askForCamera {} })
            }
        }
        if voice && !voiceSamples.isEmpty && !PhraseListener.allowed {
            list.append(Need(id: "voice", title: "Allow the microphone and speech recognition",
                             detail: "They are used to hear your lock phrase.", button: "Allow…") {
                self.askThen { $0.updateVoice() }
            })
        }
        return list
    }

    // Things not set up at all yet
    var unfinished: [Need] {
        var list: [Need] = []
        if !hasFace {
            list.append(Need(id: "face", title: "Set up your face", detail: "It unlocks your Mac.",
                             button: "Set Up…") { self.openRecorder() })
        }
        if voiceSamples.isEmpty {
            list.append(Need(id: "teach", title: "Teach ConvenLock your voice",
                             detail: "Until then, your phrase will not lock the Mac.",
                             button: "Teach…") { self.teachVoice() })
        }
        if !atLogin {
            list.append(Need(id: "login", title: "Turn on Launch at login",
                             detail: "Otherwise ConvenLock does not run after a restart.",
                             button: "Turn On") { self.setLogin(true) })
        }
        return list
    }

    func askForCamera(_ next: @escaping @MainActor @Sendable () -> Void) {
        if AVCaptureDevice.authorizationStatus(for: .video) == .notDetermined { HintPanel.post(.camera) }
        AVCaptureDevice.requestAccess(for: .video) { [weak self] allowed in
            HintPanel.post(nil)
            Task { @MainActor [weak self] in
                if allowed { next() } else { self?.openPrivacy("Privacy_Camera") }
            }
        }
    }

    private func openPrivacy(_ page: String) {
        if let url = URL(string: "x-apple.systempreferences:com.apple.preference.security?\(page)") {
            NSWorkspace.shared.open(url)
        }
    }

    // MARK: Voice lock
    private static func firstPhrase() -> String {
        let saved = UserDefaults.standard.string(forKey: "phrase") ?? ""
        let taught = UserDefaults.standard.array(forKey: "voiceprints") != nil
        // The Mac often does not recognize the name in the old example phrase
        let old = ["", "jarvis lock my mac", "lock my mac"]
        return !taught && old.contains(saved) ? "please lock the mac" : saved
    }

    // Words that are not in the dictionary, such as names, are often not recognized
    static func unusualWords(_ text: String) -> [String] {
        PhraseListener.words(text).split(separator: " ").map(String.init).filter {
            NSSpellChecker.shared.checkSpelling(of: $0, startingAt: 0, language: "en", wrap: false,
                                                inSpellDocumentWithTag: 0, wordCount: nil).location != NSNotFound
        }
    }

    @discardableResult func savePhrase(_ text: String) -> Bool {
        let clean = PhraseListener.words(text)
        guard clean.split(separator: " ").count >= 2 else {
            status = "Use at least two words for the phrase"
            NSSound.beep()
            return false
        }
        if clean != phrase {  // these belong to the old phrase
            UserDefaults.standard.removeObject(forKey: "heardAs")
            UserDefaults.standard.removeObject(forKey: "phraseSeconds")
        }
        phrase = clean
        UserDefaults.standard.set(clean, forKey: "phrase")
        status = "Lock phrase saved"
        updateVoice()
        return true
    }

    func setVoice(_ on: Bool) {
        guard on else { return keepVoice(false) }
        guard !phrase.isEmpty else {
            status = "Save a lock phrase first"
            return
        }
        guard !voiceSamples.isEmpty else { return teachVoice() }
        askThen { $0.keepVoice(true); $0.status = "Voice lock is on" }
    }

    // Say the phrase five times, so only this voice can lock the Mac
    func teachVoice() {
        guard !phrase.isEmpty else {
            status = "Save a lock phrase first"
            return
        }
        askThen {
            $0.lesson = []
            UserDefaults.standard.removeObject(forKey: "voiceLoudness")  // learned again
            $0.lessonSeconds = []
            $0.lessonWords = []
            $0.lessonRetries = 0
            $0.recordingNow = .ready
            $0.lessonNote = "Click Record when you are ready"
            $0.teaching = true
            $0.updateVoice()
        }
    }

    func recordPhrase() {
        guard lesson != nil, recordingNow == .ready else { return }
        recordingNow = .listening
        lessonNote = "Speak now"
        recordingID += 1
        let id = recordingID
        listener.record()
        // Never stay stuck, whatever happens to the microphone or the recognizer
        Task {
            try? await Task.sleep(for: .seconds(12))
            guard id == recordingID, recordingNow != .ready else { return }
            recordingNow = .ready
            lessonNote = "Nothing came back. Click Record and try again"
        }
    }

    func closeTeaching() {
        // The first time only: how to get the best out of voice lock
        if teaching, lesson == nil, !voiceSamples.isEmpty, !UserDefaults.standard.bool(forKey: "toldReady") {
            UserDefaults.standard.set(true, forKey: "toldReady")
            HintPanel.post(.ready)
        }
        recordingNow = .ready
        teaching = false
        lesson = nil
        updateVoice()
    }

    private func askThen(_ next: @escaping @MainActor @Sendable (Monitor) -> Void) {
        listener.askPermission { [weak self] allowed in
            Task { @MainActor [weak self] in
                guard let self else { return }
                if allowed { return next(self) }
                let microphone = AVCaptureDevice.authorizationStatus(for: .audio) == .authorized
                self.openPrivacy(microphone ? "Privacy_SpeechRecognition" : "Privacy_Microphone")
            }
        }
    }

    private func learn(_ print: [Double], _ seconds: Double, _ text: String) {
        guard var samples = lesson else { return }
        samples.append(print)
        lessonSeconds.append(seconds)
        lessonWords.append(text)
        guard samples.count >= Self.lessons else {
            NSSound(named: "Pop")?.play()
            lesson = samples
            lessonNote = "I heard \u{201C}\(text)\u{201D}. Click Record and say it again"
            return
        }
        // Ask again for a recording that stands out, but only twice, so this always finishes
        let scores = agreement(samples)
        if let worst = scores.indices.min(by: { scores[$0] < scores[$1] }), scores[worst] < 0.3,
           lessonRetries < 2 {
            lessonRetries += 1
            samples.remove(at: worst)
            lessonSeconds.remove(at: worst)
            lessonWords.remove(at: worst)
            lesson = samples
            lessonNote = "One of them sounded different. Click Record and say it once more"
            return
        }
        lesson = nil
        voiceSamples = samples
        UserDefaults.standard.set(samples, forKey: "voiceprints")
        UserDefaults.standard.set(Array(Set(lessonWords)).filter { $0 != phrase }, forKey: "heardAs")
        UserDefaults.standard.set(lessonSeconds.reduce(0, +) / Double(lessonSeconds.count), forKey: "phraseSeconds")
        NSSound(named: "Glass")?.play()
        lessonNote = "Your voice is saved"
        status = "Your voice is saved"
        keepVoice(true)
    }

    // In tests on short recordings, 40% let no other voice through, and 60% turned most owners away
    private let voiceLimit = 0.4

    // How well each sample agrees with the others
    private func agreement(_ samples: [[Double]]) -> [Double] {
        samples.indices.map { i in
            var others = samples
            let one = others.remove(at: i)
            return VoiceCheck.similarity(one, VoiceCheck.average(others))
        }
    }

    private func checkVoice(_ print: [Double]?) {
        guard let print else { return }
        guard alwaysListen else {
            lastSound = "Your phrase. Locking"
            log(true, "Locked by your phrase", "After the shortcut")
            endSummon()
            return lockMac()
        }
        let score = VoiceCheck.similarity(print, VoiceCheck.average(voiceSamples))
        let limit = voiceLimit
        let numbers = "Voice match \(percent(score)), needs \(percent(limit))"
        lastSound = score >= limit ? "Your phrase. " + numbers : "Your phrase, but not close enough to your voice. " + numbers
        if score >= limit {
            log(true, "Locked by your voice", numbers)
            endSummon()
            lockMac()
        } else {
            log(false, "Phrase heard, but not your voice", numbers)
        }
    }

    // MARK: Activity
    private static func loadActivity() -> [Activity] {
        guard let data = UserDefaults.standard.data(forKey: "activity") else { return [] }
        return (try? JSONDecoder().decode([Activity].self, from: data)) ?? []
    }

    private func log(_ good: Bool, _ title: String, _ detail: String) {
        activity.insert(Activity(good: good, title: title, detail: detail), at: 0)
        activity = Array(activity.prefix(30))
        UserDefaults.standard.set(try? JSONEncoder().encode(activity), forKey: "activity")
        status = title
    }

    func clearActivity() {
        activity = []
        UserDefaults.standard.removeObject(forKey: "activity")
    }

    private func percent(_ value: Double) -> String { "\(Int((max(value, 0) * 100).rounded()))%" }

    private func logUnlock() {
        guard enabled, auto else { return }
        if let typedAt, Date().timeIntervalSince(typedAt) < 6 {
            let face = "Face matched \(percent(seenSoFar.face ?? 0))"
            log(true, handsWanted == 0 ? "Unlocked with your face" : "Unlocked with face and gesture",
                handsWanted == 0 ? face : face + ", gesture matched")
        } else {
            log(false, "Unlocked with password or Touch ID", explanation())
        }
    }

    private func explanation() -> String {
        let look = seenSoFar
        if !hasFace { return "No face recorded yet" }
        if typedAt != nil { return "You were recognized, but the saved password was not accepted" }
        if AVCaptureDevice.authorizationStatus(for: .video) != .authorized {
            return "The camera is not allowed. Turn it on in Privacy & Security, Camera"
        }
        if look.frames == 0 {
            return Date().timeIntervalSince(lockedAt) < 3 ? "Unlocked before the camera was ready" : "The camera did not start"
        }
        if look.needed > 0 && look.hands == 0 { return "No hand was seen clearly" }
        guard let face = look.face else { return "No face was seen" }
        let limit = faceLimit
        if face < limit { return "Face did not match (\(percent(face)), needs \(percent(limit)))" }
        if look.needed == 0 { return leftover("Your face matched") }
        if look.hands < look.needed { return "Face matched, but your gesture needs two hands" }
        guard let gesture = look.gesture else { return "Face matched, but the hand was too far from it" }
        if gesture >= 0.25 {
            return String(format: "Face matched (%@), gesture did not (difference %.2f, limit 0.25). Hold your fingers and thumb exactly as you saved them", percent(face), gesture)
        }
        return leftover("Face and gesture matched")
    }

    private func leftover(_ matched: String) -> String {
        if password == nil { return matched + ", but no Mac password is saved" }
        if !AXIsProcessTrusted() { return matched + ", but Accessibility is not allowed" }
        return matched + " only briefly, hold still longer"
    }

    // Face alone has to match more closely than face with a gesture
    private var faceLimit: Double { handsWanted == 0 ? 0.75 : 0.65 }

    func eraseEverything() {
        guard CodeLock.ask("To erase everything") else { return }
        CodeLock.remove()
        AppGuard.shared.forget()
        for key in ["gesture2", "faces2", "voiceprints", "phraseSeconds", "heardAs", "voiceLoudness", "gesture", "faces"] {
            UserDefaults.standard.removeObject(forKey: key)
        }
        SecItemDelete(Vault.query as CFDictionary)
        password = nil
        voiceSamples = []
        lesson = nil
        teaching = false
        keepVoice(false)
        clearActivity()
        Intruders.shared.deleteAll()
        Intruders.shared.set(false)
        status = "Saved face, gesture, voice and password erased"
    }

    private func keepVoice(_ on: Bool) {
        voice = on
        UserDefaults.standard.set(on, forKey: "voice")
        if !on { heard = "" }
        updateVoice()
        updateShortcut()
    }

    func setPauseOnBattery(_ on: Bool) {
        pauseOnBattery = on
        UserDefaults.standard.set(on, forKey: "pauseOnBattery")
        updateVoice()
    }

    private var onBattery: Bool {
        guard let info = IOPSCopyPowerSourcesInfo()?.takeRetainedValue(),
              let source = IOPSGetProvidingPowerSourceType(info)?.takeUnretainedValue() else { return false }
        return source as String == kIOPMBatteryPowerKey
    }

    // What voice lock is doing now, in words
    var voiceState: String {
        if !enabled || !voice || voiceSamples.isEmpty { return "Off" }
        if !PhraseListener.allowed { return "Needs permission" }
        if !alwaysListen { return summoned ? "Listening" : "Off until you press \(shortcutName)" }
        if ProcessInfo.processInfo.isLowPowerModeEnabled { return "Paused in Low Power Mode" }
        if pauseOnBattery && onBattery { return "Paused on battery" }
        return "Listening"
    }

    // The microphone is on only while it can be useful
    private func updateVoice() {
        powerTimer?.invalidate()
        powerTimer = nil
        if voice && alwaysListen && pauseOnBattery {
            let timer = Timer.scheduledTimer(withTimeInterval: 60, repeats: false) { [weak self] _ in
                MainActor.assumeIsolated { self?.updateVoice() }
            }
            timer.tolerance = 20
            powerTimer = timer
        }
        let teachingNow = lesson != nil
        guard teachingNow || voiceState == "Listening", !isLocked, !screenAsleep, !phrase.isEmpty,
              PhraseListener.allowed else { return listener.stop() }

        var rules = ListenRules()
        rules.phrase = phrase
        rules.teaching = teachingNow
        rules.heardAs = UserDefaults.standard.stringArray(forKey: "heardAs") ?? []
        if !teachingNow {
            rules.voice = alwaysListen ? VoiceCheck.average(voiceSamples) : []
            rules.closeEnough = voiceLimit - 0.06  // only near misses are worth turning into words
            let usual = UserDefaults.standard.double(forKey: "phraseSeconds")
            if usual > 0 { rules.shortest = min(max(0.35, usual * 0.55), 0.9) }
            rules.longest = usual > 0 ? min(max(usual * 1.4 + 0.5, 1.5), 5) : 2.5  // only sounds about as long as your phrase
            rules.loudness = UserDefaults.standard.object(forKey: "voiceLoudness") as? Float
        }
        listener.start(rules) { [weak self] heard in
            Task { @MainActor [weak self] in self?.hear(heard) }
        }
    }

    private func hear(_ sound: Heard) {
        guard !isLocked else { return }
        switch sound {
        case .level(let value):
            if lesson != nil { level = value }
        case .problem(let text):
            status = text
            lessonNote = text
            recordingNow = .ready
        case .ignored(let text):
            if lastSound != text { lastSound = text }  // no needless redrawing
        case .checking:
            if lesson != nil {
                recordingNow = .checking
                lessonNote = "Checking…"
            }
        case .note(let text):
            recordingNow = .ready
            if lesson != nil { lessonNote = text }
        case .words(let text, let match, let print, let seconds):
            heard = text
            if !text.isEmpty {
                lastWords = text
                lastMatched = match
            }
            if lesson != nil {
                recordingNow = .ready
                if match { learn(print, seconds, text) } else if !text.isEmpty {
                    lessonNote = "I heard \u{201C}\(text)\u{201D}. Click Record and say \u{201C}\(phrase)\u{201D}"
                }
            } else if match, voice, enabled {
                checkVoice(print)
            } else {
                lastSound = text.isEmpty ? "Heard you, but could not make out the words"
                    : "Not your phrase"
            }
        }
    }

    func lockMac() {
        let asked = Date()
        // The system call behind Lock Screen; it needs no Accessibility permission
        typealias LockCall = @convention(c) () -> Int32
        if let library = dlopen("/System/Library/PrivateFrameworks/login.framework/Versions/Current/login", RTLD_LAZY),
           let symbol = dlsym(library, "SACLockScreenImmediate") {
            _ = unsafeBitCast(symbol, to: LockCall.self)()
        } else {
            pressLockKeys()
        }
        // If the Mac did not lock, try the keyboard shortcut, then listen again
        Task {
            try? await Task.sleep(for: .seconds(1.5))
            if lockedAt < asked && !screenIsLocked { pressLockKeys() }
            try? await Task.sleep(for: .seconds(1.5))
            if lockedAt < asked && !screenIsLocked {
                status = "Heard the phrase, but could not lock the Mac"
                updateVoice()
            }
        }
    }

    private func pressLockKeys() {  // Control + Command + Q
        for down in [true, false] {
            let event = CGEvent(keyboardEventSource: nil, virtualKey: 12, keyDown: down)
            event?.flags = [.maskControl, .maskCommand]
            event?.post(tap: .cghidEventTap)
        }
    }

    var cameraIsOn: Bool { cameraOn }

    private var snapping = false      // the camera is on only to photograph someone
    private var waiting: String?      // a photo to take when the face check ends
    private var lastCaught = Date.distantPast
    private var missedLooks = 0       // face checks on the lock screen that found no owner

    private func startCamera(wantImage: Bool, needHands: Bool, _ use: @escaping @MainActor (Seen) -> Void) {
        run += 1
        snapping = false
        cameraOn = true
        let current = run
        camera.start(wantImage: wantImage, needHands: needHands) { [weak self] seen in
            Task { @MainActor [weak self] in
                if self?.run == current { use(seen) }
            }
        }
    }

    private func stopCamera() {
        run += 1
        snapping = false
        cameraOn = false
        camera.stop()
    }

    // MARK: Recording
    // How many hands unlocking needs: 0 is face only
    private static func loadHands() -> Int {
        if let saved = UserDefaults.standard.object(forKey: "unlockHands") as? Int { return saved }
        let gestures = UserDefaults.standard.array(forKey: "gesture2") as? [[[Double]]] ?? []
        return gestures.first?.count ?? 1
    }

    // What the recorder is set to, which is saved only with a new recording
    @Published var recordHands = 1

    func openRecorder() {
        askForCamera { [weak self] in self?.showRecorder() }
    }

    private func showRecorder() {
        if window == nil {
            let w = NSWindow(contentRect: NSRect(x: 0, y: 0, width: 720, height: 680),
                             styleMask: [.titled, .closable], backing: .buffered, defer: false)
            w.isReleasedWhenClosed = false
            w.title = "Set up face unlock"
            w.contentView = NSHostingView(rootView: Recorder(m: self))
            w.center()
            window = w
        }
        recordHands = handsWanted
        note = ""
        NSApp.activate(ignoringOtherApps: true)
        window?.makeKeyAndOrderFront(nil)
        retake()
    }

    func setRecordHands(_ count: Int) {
        recordHands = count
        note = ""
        retake()
    }

    // True when the picture has everything the chosen mode needs
    var readyToCapture: Bool {
        guard let live else { return false }
        return !live.faces.isEmpty && live.hands.count >= recordHands
    }

    func retake() {
        phase = .live
        collecting = false
        countdown = 0
        shots = 0
        burst = []
        shot = nil
        live = nil
        captureID += 1
        readySince = nil
        autoAfter = Date().addingTimeInterval(note.isEmpty ? 1 : 2.5)
        startCamera(wantImage: true, needHands: recordHands > 0) { [weak self] seen in
            guard let self else { return }
            if self.window?.isVisible != true { return self.stopCamera() }
            self.picture = seen.image
            self.live = seen
            guard self.collecting else { return self.autoCapture() }
            if Date().timeIntervalSince(self.captureStarted) > 10 {
                self.note = self.recordHands == 2 ? "I couldn't see your face and both hands clearly. Try again."
                    : self.recordHands == 1 ? "I couldn't see your face and hand clearly. Try again."
                    : "I couldn't see your face clearly. Try again."
                return self.retake()
            }
            guard !seen.faces.isEmpty, seen.hands.count >= self.recordHands else { return }
            self.burst.append(seen)
            self.shots = self.burst.count
            if self.burst.count == Self.shotsNeeded { self.choose(seen) }
        }
    }

    // Count down by itself once everything is in view, ignoring brief flickers
    private func autoCapture() {
        let now = Date()
        if readyToCapture {
            lastReady = now
            if readySince == nil { readySince = now }
        } else if now.timeIntervalSince(lastReady) > 0.8 {
            readySince = nil
            if countdown > 0 {  // the face or a hand left the picture
                captureID += 1
                countdown = 0
            }
        }
        if countdown == 0, now > autoAfter, let readySince, now.timeIntervalSince(readySince) > 0.6 {
            capture()
        }
    }

    private func capture() {
        note = ""
        captureID += 1
        let current = captureID
        countdown = 3
        Task {
            for n in [3, 2, 1] {
                countdown = n
                try? await Task.sleep(for: .seconds(1))
                guard current == captureID, phase == .live else { return }
            }
            countdown = 0
            burst = []
            captureStarted = Date()
            collecting = true
        }
    }

    private func choose(_ seen: Seen) {
        stopCamera()
        collecting = false
        shot = seen
        picture = seen.image
        face = 0  // largest face preselected
        let mine = seen.faces[0].box
        let order = seen.hands.indices.sorted {
            abs(seen.hands[$0].wrist.x - mine.midX) < abs(seen.hands[$1].wrist.x - mine.midX)
        }
        hands = Set(order.prefix(recordHands))
        phase = .pick
    }

    func toggle(hand i: Int) {
        if hands.contains(i) { hands.remove(i) } else {
            if recordHands == 1 { hands = [] }
            if hands.count < recordHands { hands.insert(i) }
        }
    }

    func save() {
        guard let shot, hands.count == recordHands else { return }
        let at = CGPoint(x: shot.faces[face].box.midX, y: shot.faces[face].box.midY)
        let picked = hands.map { shot.hands[$0].wrist }.sorted { $0.x < $1.x }
        var poses: [[[Double]]] = [], prints: [[Double]] = []
        for seen in burst {
            func far(_ a: CGPoint, _ b: CGPoint) -> CGFloat { hypot(a.x - b.x, a.y - b.y) }
            guard let f = seen.faces.min(by: {
                far(CGPoint(x: $0.box.midX, y: $0.box.midY), at) < far(CGPoint(x: $1.box.midX, y: $1.box.midY), at)
            }) else { continue }
            let found = picked.compactMap { p in
                seen.hands.filter { far($0.wrist, p) < 0.15 }.min { far($0.wrist, p) < far($1.wrist, p) }
            }
            if found.count == picked.count {
                poses.append(found.map(\.pose))
                prints.append(f.print)
            }
        }
        guard prints.count >= 4 else {
            note = "You moved too much. Hold still and try again."
            return retake()
        }
        UserDefaults.standard.set(poses, forKey: "gesture2")
        UserDefaults.standard.set(prints, forKey: "faces2")
        UserDefaults.standard.set(recordHands, forKey: "unlockHands")
        handsWanted = recordHands
        phase = .saved
        status = "Face unlock is set up"
        setAuto(true)
    }

    func done() {
        window?.close()
        captureID += 1
        countdown = 0
        collecting = false
        live = nil
        stopCamera()
    }

    // MARK: Unlocking
    func savePassword() {
        let alert = NSAlert()
        alert.messageText = "Enter your Mac login password"
        alert.informativeText = "Click the eye to check it before you save."
        let box = PeekField(width: 274, height: 24, size: 13)
        alert.accessoryView = box
        alert.addButton(withTitle: "Save")
        alert.addButton(withTitle: "Cancel")
        alert.layout()
        alert.window.initialFirstResponder = box.field
        NSApp.activate(ignoringOtherApps: true)
        guard alert.runModal() == .alertFirstButtonReturn, !box.text.isEmpty else { return }
        if Vault.save(box.text) {
            password = box.text
            status = "Password saved"
        }
    }

    func setAuto(_ on: Bool) {
        auto = on
        UserDefaults.standard.set(on, forKey: "auto")
        status = on ? "Ready" : "Face unlock is off"
    }

    func setEnabled(_ on: Bool) {
        guard on || CodeLock.ask("To turn ConvenLock off") else {
            objectWillChange.send()  // puts the switch back
            return
        }
        enabled = on
        UserDefaults.standard.set(!on, forKey: "disabled")  // stays after restart
        status = on ? "Ready" : "Disabled"
        if !on { unlocked() }
        updateVoice()
    }

    func setLogin(_ on: Bool) {
        do {
            if on { try SMAppService.mainApp.register() } else { try SMAppService.mainApp.unregister() }
        } catch {
            status = "Login item failed: \(error.localizedDescription)"
        }
        atLogin = SMAppService.mainApp.status == .enabled
    }

    private func locked() {
        AppGuard.shared.close()
        if summoned { endSummon() }  // off until the shortcut is pressed again
        guard enabled else { return }
        attempts = 0
        typedAt = nil
        seenSoFar = Look()
        done()
        look()  // camera starts at once
        watchForReturn()
    }

    // After the first seconds, any key or touch starts the camera again.
    // It stops while the screen is off, so a sleeping screen costs nothing.
    private func watchForReturn() {
        timer?.invalidate()
        guard enabled, isLocked, !screenAsleep else { return }
        let watch = Timer.scheduledTimer(withTimeInterval: 0.5, repeats: true) { [weak self] _ in
            MainActor.assumeIsolated {
                guard let self else { return }
                if Date().timeIntervalSince(self.lockedAt) < 5 { return self.look() }
                if let any = CGEventType(rawValue: ~0),
                   CGEventSource.secondsSinceLastEventType(.hidSystemState, eventType: any) < 0.6 {
                    self.look()
                }
            }
        }
        watch.tolerance = 0.1
        timer = watch
    }

    private func unlocked() {
        timer?.invalidate()
        stopCamera()
    }

    private func look() {
        let gestures = UserDefaults.standard.array(forKey: "gesture2") as? [[[Double]]] ?? []
        let prints = UserDefaults.standard.array(forKey: "faces2") as? [[Double]] ?? []
        let needed = Self.loadHands()
        guard enabled, auto, isLocked, !screenAsleep, !cameraOn, attempts < 2, !prints.isEmpty,
              needed == 0 || !gestures.isEmpty,
              AVCaptureDevice.authorizationStatus(for: .video) == .authorized else { return }
        // Face only: wait for a key or touch, or the Mac would unlock again right after you lock it
        if needed == 0 {
            guard Date().timeIntervalSince(lockedAt) > 2, let any = CGEventType(rawValue: ~0),
                  CGEventSource.secondsSinceLastEventType(.hidSystemState, eventType: any) < 1 else { return }
        }
        streak = 0
        startCamera(wantImage: false, needHands: needed > 0) { [weak self] seen in
            guard let self else { return }
            let good = self.matches(seen, gestures, prints)
            self.streak = good ? self.streak + 1 : max(0, self.streak - 1)
            if self.streak >= (needed == 0 ? 5 : 3) { self.unlock() }
        }
        let current = run
        let sinceLock = Date().timeIntervalSince(lockedAt)
        DispatchQueue.main.asyncAfter(deadline: .now() + 15) { [weak self] in
            guard let self, self.run == current else { return }
            self.stopCamera()
            // The first check runs by itself, while the owner walks away
            guard sinceLock > 5, self.isLocked else { return }
            self.missedLooks += 1
            if self.missedLooks == 2 { self.caught("Tried to unlock your Mac", always: false) }
        }
    }

    // App Lock: the same face and gesture as for the Mac. false when it cannot run.
    func checkOwner(_ done: @escaping @MainActor (Bool) -> Void) -> Bool {
        let gestures = UserDefaults.standard.array(forKey: "gesture2") as? [[[Double]]] ?? []
        let prints = UserDefaults.standard.array(forKey: "faces2") as? [[Double]] ?? []
        let needed = Self.loadHands()
        guard !cameraOn || snapping, !prints.isEmpty, needed == 0 || !gestures.isEmpty,
              AVCaptureDevice.authorizationStatus(for: .video) == .authorized else { return false }
        waiting = nil
        streak = 0
        seenSoFar = Look()
        final class Flag { var finished = false }
        let flag = Flag()
        startCamera(wantImage: false, needHands: needed > 0) { [weak self] seen in
            guard let self, !flag.finished else { return }
            self.streak = self.matches(seen, gestures, prints) ? self.streak + 1 : max(0, self.streak - 1)
            guard self.streak >= (needed == 0 ? 5 : 3) else { return }
            flag.finished = true
            self.waiting = nil
            self.stopCamera()
            done(true)
        }
        let current = run
        DispatchQueue.main.asyncAfter(deadline: .now() + 10) { [weak self] in
            guard let self, !flag.finished, self.run == current else { return }
            flag.finished = true
            self.stopCamera()
            done(false)
        }
        return true
    }

    func stopChecking() {
        stopCamera()
        if let waiting { caught(waiting, always: true) }
    }

    // Takes one photo of someone who tried to get in. A photo with the owner's face is not kept.
    func caught(_ what: String, always: Bool) {
        guard Intruders.shared.on, Date().timeIntervalSince(lastCaught) > 60,
              AVCaptureDevice.authorizationStatus(for: .video) == .authorized else { return waiting = nil }
        if cameraOn {  // the face check is using the camera, so take it right after
            if !snapping { waiting = what }
            return
        }
        let title = waiting ?? what
        let keepAnyway = always || waiting != nil
        waiting = nil
        let prints = UserDefaults.standard.array(forKey: "faces2") as? [[Double]] ?? []
        final class Shot { var frames = 0; var image: CGImage? }
        let shot = Shot()
        startCamera(wantImage: true, needHands: false) { [weak self] seen in
            guard let self else { return }
            shot.frames += 1
            shot.image = seen.image ?? shot.image
            guard shot.frames >= 5, !seen.faces.isEmpty else { return }  // the first pictures are dark
            self.stopCamera()
            let owner = seen.faces.contains { face in
                prints.contains { VoiceCheck.similarity($0, face.print) >= 0.55 }
            }
            if !owner { self.keepPhoto(shot.image, title) }
        }
        snapping = true
        let current = run
        DispatchQueue.main.asyncAfter(deadline: .now() + 4) { [weak self] in
            guard let self, self.run == current else { return }
            self.stopCamera()
            if keepAnyway { self.keepPhoto(shot.image, title) }
        }
    }

    private func keepPhoto(_ image: CGImage?, _ what: String) {
        guard let image, Intruders.shared.add(image, what) else { return }
        lastCaught = Date()
        log(false, what, "See the photo on the Home tab. It is deleted after 24 hours unless you save it")
    }

    private func matches(_ seen: Seen, _ gestures: [[[Double]]], _ prints: [[Double]]) -> Bool {
        seenSoFar.frames += 1
        seenSoFar.hands = max(seenSoFar.hands, seen.hands.count)
        func score(_ face: Face) -> Double {
            prints.map { VoiceCheck.similarity($0, face.print) }.max() ?? 0
        }
        let count = Self.loadHands()
        seenSoFar.needed = count
        guard let mine = seen.faces.max(by: { score($0) < score($1) }) else { return false }
        let face = score(mine)
        seenSoFar.face = max(seenSoFar.face ?? 0, face)
        guard face >= faceLimit else { return false }
        if count == 0 { return true }

        func gap(_ hand: Hand, _ face: Face) -> Double {
            hypot((hand.wrist.x - face.box.midX) * seen.aspect, hand.wrist.y - face.box.midY)
        }
        // Only hands near my face, and nearer to it than to anyone else's
        let near = seen.hands.filter { hand in
            gap(hand, mine) < mine.box.width * seen.aspect * 3.5
                && seen.faces.allSatisfy { gap(hand, $0) >= gap(hand, mine) }
        }.sorted { gap($0, mine) < gap($1, mine) }
        guard near.count >= count else { return false }

        // One recorded hand may match either hand shown; two are compared left to right
        let choices: [[Hand]] = count == 1 ? near.map { [$0] }
            : [near.prefix(count).sorted { $0.wrist.x < $1.wrist.x }]
        var best = Double.infinity
        for hands in choices {
            for saved in gestures where saved.count == count {
                var worst = 0.0
                for i in 0..<count { worst = max(worst, difference(saved[i], hands[i].pose)) }
                best = min(best, worst)
            }
        }
        if best.isFinite { seenSoFar.gesture = min(seenSoFar.gesture ?? best, best) }
        return best < 0.25
    }

    // Average distance between two poses, using only the joints visible in both
    private func difference(_ a: [Double], _ b: [Double]) -> Double {
        var joints: [Int] = []
        var sizeA = 0.0, sizeB = 0.0
        for i in stride(from: 0, to: min(a.count, b.count) - 1, by: 2) where a[i].isFinite && b[i].isFinite {
            joints.append(i)
            sizeA = max(sizeA, hypot(a[i], a[i + 1]))
            sizeB = max(sizeB, hypot(b[i], b[i + 1]))
        }
        guard joints.count >= 14, sizeA > 0, sizeB > 0 else { return .infinity }
        var total = 0.0
        for i in joints {
            total += hypot(a[i] / sizeA - b[i] / sizeB, a[i + 1] / sizeA - b[i + 1] / sizeB)
        }
        return total / Double(joints.count)
    }

    private func unlock() {
        attempts += 1  // at most two password attempts per lock
        stopCamera()
        guard screenIsLocked, let password else {
            if password == nil { log(false, "Could not unlock", "Save your Mac password in ConvenLock first") }
            return
        }
        guard AXIsProcessTrusted() else {
            attempts = 2
            return log(false, "Could not unlock", "Allow ConvenLock under Privacy & Security, Accessibility")
        }
        typedAt = Date()
        var wake = IOPMAssertionID(0)
        IOPMAssertionDeclareUserActivity("ConvenLock unlock" as CFString, kIOPMUserActiveLocal, &wake)
        func press(_ code: CGKeyCode, _ text: String? = nil, _ flags: CGEventFlags = []) {
            for down in [true, false] {
                let event = CGEvent(keyboardEventSource: nil, virtualKey: code, keyDown: down)
                event?.flags = flags
                if let text {
                    let units = Array(text.utf16)
                    event?.keyboardSetUnicodeString(stringLength: units.count, unicodeString: units)
                }
                event?.post(tap: .cghidEventTap)
            }
            usleep(10_000)
        }
        press(0, nil, .maskCommand)
        password.forEach { press(0, String($0)) }
        press(36)
    }
}

// Judges how easy a gesture is to repeat, and says how to make it better
struct GestureAdvice {
    private(set) var tips: [String] = []

    init(_ hands: [Hand]) {
        for hand in hands { judge(hand) }
    }

    private mutating func add(_ tip: String) {
        if !tips.contains(tip) { tips.append(tip) }
    }

    private mutating func judge(_ hand: Hand) {
        func joint(_ i: Int) -> CGPoint? {
            guard hand.pose.count > i * 2 + 1, hand.pose[i * 2].isFinite, hand.pose[i * 2 + 1].isFinite
            else { return nil }
            return CGPoint(x: hand.pose[i * 2], y: hand.pose[i * 2 + 1])
        }
        func gap(_ a: CGPoint, _ b: CGPoint) -> Double { Double(hypot(a.x - b.x, a.y - b.y)) }

        if hand.box.height < 0.18 { add("Move your hand closer to the camera.") }
        if (0..<21).contains(where: { joint($0) == nil }) {
            add("Part of your hand is hidden. Turn your palm to the camera, so every finger can be seen.")
        }

        // Straight or folded is easy to repeat; halfway is not
        var bent: [String] = []
        for (name, base) in [("index", 5), ("middle", 9), ("ring", 13), ("little", 17)] {
            guard let a = joint(base), let b = joint(base + 1), let c = joint(base + 2), let d = joint(base + 3)
            else { continue }
            let length = gap(a, b) + gap(b, c) + gap(c, d)
            if length > 0, (0.62...0.9).contains(gap(a, d) / length) { bent.append(name) }
        }
        if !bent.isEmpty {
            add("Your \(bent.joined(separator: " and ")) finger\(bent.count > 1 ? "s are" : " is") half bent. Make \(bent.count > 1 ? "them" : "it") fully straight or fully folded.")
        }

        // The thumb moves most, so it should be clearly out or clearly tucked in
        if let tip = joint(4), let index = joint(5), let middle = joint(9), let wrist = joint(0) {
            let palm = gap(wrist, middle)
            if palm > 0, (0.35...0.7).contains(gap(tip, index) / palm) {
                add("Your thumb can easily move. Stretch it out to the side, or press it flat against your hand.")
            }
        }
    }
}

struct GestureAdviceView: View {
    let advice: GestureAdvice

    var body: some View {
        VStack(alignment: .leading, spacing: 4) {
            switch advice.tips.count {
            case 0: Label("Good gesture. It is easy to repeat.", systemImage: "checkmark.circle.fill").foregroundStyle(.green)
            case 1: Label("This works, but it can be better.", systemImage: "exclamationmark.circle.fill").foregroundStyle(.orange)
            default: Label("This gesture is hard to repeat. Try again with these tips.", systemImage: "exclamationmark.triangle.fill").foregroundStyle(.orange)
            }
            ForEach(advice.tips.prefix(3), id: \.self) { Text($0).font(.callout).foregroundStyle(.secondary) }
        }
        .fixedSize(horizontal: false, vertical: true)
    }
}

struct Recorder: View {
    @ObservedObject var m: Monitor

    var body: some View {
        VStack(spacing: 14) {
            Picker("Unlock with", selection: Binding(
                get: { m.recordHands }, set: { m.setRecordHands($0) })) {
                Text("Face only").tag(0)
                Text("Face and one hand").tag(1)
                Text("Face and two hands").tag(2)
            }
            .pickerStyle(.segmented)
            .disabled(m.phase == .live && m.shots > 0)

            preview
            Text(instruction).multilineTextAlignment(.center)
                .frame(maxWidth: .infinity, minHeight: 36)
            if m.phase == .pick, m.recordHands > 0, let shot = m.shot {
                GestureAdviceView(advice: GestureAdvice(m.hands.compactMap {
                    shot.hands.indices.contains($0) ? shot.hands[$0] : nil
                }))
            }
            controls
        }
        .padding(20)
        .frame(width: 720, height: 680)
    }

    private var preview: some View {
        ZStack {
            RoundedRectangle(cornerRadius: 12).fill(.black)
            if let picture = m.picture {
                // Mirrored, so it behaves like a mirror
                Image(decorative: picture, scale: 1).resizable().scaledToFit()
                    .overlay { GeometryReader { g in marks(g.size) } }
                    .scaleEffect(x: -1, y: 1)
            } else {
                ProgressView("Starting camera…")
            }
            if m.countdown > 0 {
                Text("\(m.countdown)").font(.system(size: 110, weight: .bold)).foregroundStyle(.white)
                    .shadow(radius: 8)
            }
            if m.phase == .saved {
                VStack {
                    Spacer()
                    Label("Saved", systemImage: "checkmark.circle.fill")
                        .font(.title3.bold()).foregroundStyle(.white)
                        .padding(.horizontal, 16).padding(.vertical, 8)
                        .background(.green, in: Capsule())
                        .padding(.bottom, 14)
                }
            }
        }
        .frame(width: 680, height: 382)
        .clipShape(RoundedRectangle(cornerRadius: 12))
    }

    private var instruction: String {
        switch m.phase {
        case .live:
            if m.countdown > 0 { return "Hold still" }
            if m.shots > 0 { return "Hold still, recording" }
            if !m.note.isEmpty { return m.note }
            if m.recordHands == 0 {
                return "Look at the camera and it starts by itself. Face only is quickest, but a photo of you could unlock your Mac. After locking, press any key and look at the camera."
            }
            return m.recordHands == 1 ? "Look at the camera and hold one hand gesture beside your face. It starts by itself."
                : "Look at the camera and hold a gesture with both hands, one on each side of your face. It starts by itself."
        case .pick:
            return m.recordHands == 0 ? "Save this one? Green is the face that will be saved. Click another face to change it."
                : "Save this one? Green is your face and yellow is your gesture. Click a box to change what is saved."
        case .saved:
            return m.recordHands == 0 ? "This face will unlock your Mac" : "This face and gesture will unlock your Mac"
        }
    }

    @ViewBuilder private var controls: some View {
        switch m.phase {
        case .live:
            if m.shots > 0 {
                ProgressView(value: Double(m.shots), total: Double(Monitor.shotsNeeded)).frame(width: 260)
            } else {
                HStack(spacing: 18) {
                    found("Face", (m.live?.faces.isEmpty == false))
                    if m.recordHands > 0 {
                        let count = min(m.live?.hands.count ?? 0, m.recordHands)
                        found(m.recordHands == 1 ? "Hand" : "Hands \(count) of 2", count == m.recordHands)
                    }
                }
            }
        case .pick:
            HStack {
                Button("Retake") { m.retake() }.controlSize(.large)
                Button("Save") { m.save() }
                    .buttonStyle(.borderedProminent).controlSize(.large)
                    .keyboardShortcut(.defaultAction)
                    .disabled(m.hands.count != m.recordHands)
            }
        case .saved:
            HStack {
                Button("Retake") { m.retake() }.controlSize(.large)
                Button("Done") { m.done() }
                    .buttonStyle(.borderedProminent).controlSize(.large)
                    .keyboardShortcut(.defaultAction)
            }
        }
    }

    private func found(_ name: String, _ yes: Bool) -> some View {
        Label(name, systemImage: yes ? "checkmark.circle.fill" : "circle")
            .foregroundStyle(yes ? Color.green : Color.secondary)
    }

    @ViewBuilder private func marks(_ size: CGSize) -> some View {
        if let seen = m.shot ?? m.live {
            let fixed = m.shot != nil
            ForEach(seen.faces.indices, id: \.self) { i in
                mark(seen.faces[i].box, size, (fixed ? m.face == i : i == 0) ? .green : .red) {
                    if m.phase == .pick { m.face = i }
                }
            }
            ForEach(seen.hands.indices, id: \.self) { i in
                mark(seen.hands[i].box, size, !fixed || m.hands.contains(i) ? .yellow : .gray) {
                    if m.phase == .pick { m.toggle(hand: i) }
                }
            }
        }
    }

    private func mark(_ box: CGRect, _ size: CGSize, _ color: Color, _ tap: @escaping () -> Void) -> some View {
        RoundedRectangle(cornerRadius: 8).stroke(color, lineWidth: 3)
            .contentShape(Rectangle())
            .frame(width: box.width * size.width, height: box.height * size.height)
            .onTapGesture(perform: tap)
            .position(x: box.midX * size.width, y: (1 - box.midY) * size.height)
    }
}

struct TeachVoiceView: View {
    @ObservedObject var m: Monitor

    private var finished: Bool { m.lesson == nil }
    private var count: Int { m.lesson?.count ?? Monitor.lessons }

    var body: some View {
        VStack(spacing: 18) {
            ZStack {
                Circle().fill((finished ? Color.green : Color.accentColor).opacity(0.18))
                    .frame(width: 96, height: 96)
                    .scaleEffect(finished ? 1 : 1 + CGFloat(m.level) * 0.35)
                    .animation(.easeOut(duration: 0.12), value: m.level)
                Image(systemName: finished ? "checkmark" : "mic.fill")
                    .font(.system(size: 34, weight: .semibold))
                    .foregroundStyle(finished ? Color.green : Color.accentColor)
            }
            .frame(height: 130)

            Text(finished ? "Your voice is saved" : "Teach ConvenLock your voice").font(.title2.bold())
            if finished {
                Text("To lock your Mac: " + m.howToLock)
                    .multilineTextAlignment(.center)
            } else {
                VStack(spacing: 8) {
                    Text("Click Record, then say this. Do it \(Monitor.lessons) times:")
                    Text("\u{201C}\(m.phrase)\u{201D}").font(.title3.bold())
                }
                .multilineTextAlignment(.center)
            }
            HStack(spacing: 10) {
                ForEach(0..<Monitor.lessons, id: \.self) { i in
                    Image(systemName: i < count ? "checkmark.circle.fill" : "circle")
                        .font(.title2)
                        .foregroundStyle(i < count ? Color.green : Color.secondary)
                }
            }
            .accessibilityElement()
            .accessibilityLabel("\(count) of \(Monitor.lessons) recorded")
            if !finished {
                Text(m.lessonNote).foregroundStyle(.secondary).multilineTextAlignment(.center)
                    .frame(minHeight: 36)
                Text("Sit where you normally do, in a quiet room, and use your normal voice. To change the phrase, cancel first.")
                    .font(.caption).foregroundStyle(.secondary).multilineTextAlignment(.center)
            }
            if finished {
                Button("Done") { m.closeTeaching() }
                    .buttonStyle(.borderedProminent).controlSize(.large).keyboardShortcut(.defaultAction)
            } else {
                HStack {
                    Button("Cancel") { m.closeTeaching() }.keyboardShortcut(.cancelAction)
                    Button(m.recordingNow == .listening ? "Listening…"
                           : m.recordingNow == .checking ? "Checking…" : "Record") { m.recordPhrase() }
                        .buttonStyle(.borderedProminent).keyboardShortcut(.defaultAction)
                        .disabled(m.recordingNow != .ready)
                }
                .controlSize(.large)
            }
        }
        .padding(24)
        .frame(width: 420)
    }
}

// MARK: Hints
// Says what to click while macOS asks a question
nonisolated enum Hint: Sendable {
    case keychain, camera, microphone, speech, accessibility  // while macOS asks
    case speak         // after the shortcut
    case appLock, pin, info
    case login, ready                                          // things worth knowing

    var title: String {
        switch self {
        case .keychain: return "macOS is asking about your saved password"
        case .camera: return "macOS is asking about the camera"
        case .microphone: return "macOS is asking about the microphone"
        case .speech: return "macOS is asking about speech recognition"
        case .accessibility: return "Let ConvenLock unlock your Mac"
        case .login: return "Launch at login is off"
        case .ready: return "Voice lock is on"
        case .speak: return "Listening\u{2026} Say your lock phrase"
        case .appLock: return "Your app is locked"
        case .pin: return "Your PIN is on"
        case .info: return "Not sure what something does?"
        }
    }

    var icon: String {
        switch self {
        case .login: return "exclamationmark.triangle.fill"
        case .ready: return "lightbulb.fill"
        case .speak: return "mic.fill"
        case .appLock: return "lock.fill"
        case .pin: return "number"
        case .info: return "questionmark"
        default: return "hand.point.up.left.fill"
        }
    }

    var steps: [String] {
        switch self {
        case .keychain: return ["Type your Mac password.", "Click **Always Allow**, so it does not ask again."]
        case .camera: return ["Click **Allow**, so ConvenLock can see your face."]
        case .microphone: return ["Click **Allow**, so ConvenLock can hear your phrase.", "One more question comes next."]
        case .speech: return ["Click **Allow**, so ConvenLock can understand your phrase."]
        case .accessibility: return ["Click **Open System Settings**.",
                                     "Turn on the switch next to **ConvenLock**.",
                                     "Already on? Select ConvenLock, click **\u{2212}**, then add it again with **+**."]
        case .login: return ["In ConvenLock, turn on **Launch at login**. Without it, nothing works after a restart.",
                             "After a restart, type your Mac password once. After that, your face and voice work by themselves."]
        case .appLock: return ["It opens with your face and gesture, or your PIN.",
                               "If someone force quits ConvenLock to get in, your Mac locks."]
        case .pin: return ["It is asked before anyone can open, turn off or quit ConvenLock.",
                           "Forgot it? Reset it with **Touch ID** or your **Mac password**."]
        case .info: return ["Click **How it works** next to any feature. It says what the feature does, and what happens if someone tries to get around it."]
        case .speak: return ["It turns off when your Mac locks. Press the shortcut again to cancel."]
        case .ready: return ["Say your phrase, with a short pause before and after it.",
                             "Talk normally, near your Mac. Music, TV or other people talking can hide your voice.",
                             "Prefer a shortcut? Choose it next to **Listen** under **Face & Voice**. It uses the least battery."]
        }
    }
}

// The hint shows inside the ConvenLock window, so other windows cover it like anything else
final class HintPanel: ObservableObject {
    static let shared = HintPanel()
    @Published private(set) var hint: Hint?
    private var timer: Timer?

    // nil hides the hint
    nonisolated static func post(_ hint: Hint?) {
        DispatchQueue.main.async { MainActor.assumeIsolated { shared.show(hint) } }
    }

    static func close() { shared.show(nil) }

    private func show(_ new: Hint?) {
        timer?.invalidate()
        timer = nil
        if hint != new { hint = new }
        if new == nil { Monitor.shared.objectWillChange.send() }  // a permission may have changed

        // macOS does not say when Accessibility is switched on, so check for up to three minutes
        guard new == .accessibility else { return }
        let end = Date().addingTimeInterval(180)
        timer = Timer.scheduledTimer(withTimeInterval: 1, repeats: true) { _ in
            if AXIsProcessTrusted() || Date() > end { HintPanel.post(nil) }
        }
    }
}

// Says which words to use in the lock phrase, and warns about unusual ones
struct PhraseAdvice: View {
    let phrase: String

    var body: some View {
        let odd = Monitor.unusualWords(phrase)
        VStack(alignment: .leading, spacing: 4) {
            if !odd.isEmpty {
                Label("Your Mac may not recognize \u{201C}\(odd.joined(separator: ", "))\u{201D}. Try a common word instead.",
                      systemImage: "exclamationmark.triangle.fill")
                    .foregroundStyle(.orange)
            }
            Text("Use two or more everyday English words, like \u{201C}please lock the mac\u{201D}. Avoid names and rare words like Jarvis or Omega. They are often heard wrong.")
                .foregroundStyle(.secondary)
        }
        .font(.callout)
        .fixedSize(horizontal: false, vertical: true)
    }
}

struct HintView: View {
    let hint: Hint
    @State private var shown = false

    var body: some View {
        HStack(alignment: .top, spacing: 14) {
            Image(systemName: hint.icon).font(.title2).foregroundStyle(.white)
                .frame(width: 40, height: 40)
                .background(Color.accentColor, in: Circle())
                .symbolEffect(.bounce, value: shown)
            VStack(alignment: .leading, spacing: 5) {
                Text(hint.title).font(.headline)
                ForEach(hint.steps.indices, id: \.self) { i in
                    Text(LocalizedStringKey((hint.steps.count > 1 ? "\(i + 1). " : "") + hint.steps[i]))
                        .font(.callout).fixedSize(horizontal: false, vertical: true)
                }
            }
            Spacer(minLength: 0)
            Button { HintPanel.close() } label: { Image(systemName: "xmark").font(.callout.bold()) }
                .buttonStyle(.plain).foregroundStyle(.secondary)
                .accessibilityLabel("Close hint")
        }
        .padding(16)
        .background(Color.accentColor.opacity(0.18), in: RoundedRectangle(cornerRadius: 14))
        .background(Color(nsColor: .windowBackgroundColor), in: RoundedRectangle(cornerRadius: 14))
        .overlay(RoundedRectangle(cornerRadius: 14).stroke(Color.accentColor, lineWidth: 1.5))
        .shadow(color: .black.opacity(0.45), radius: 14, y: 5)
        .onAppear { shown = true }
    }
}

// Shown the first time the app opens, and again from Options
struct GuideView: View {
    @ObservedObject var m: Monitor
    @State private var step = 0
    @State private var phrase = Monitor.shared.phrase
    private let last = 4

    private var done: Bool {
        switch step {
        case 1: return m.hasFace
        case 2: return m.hasPassword && m.canType
        case 3: return !m.voiceSamples.isEmpty
        default: return true
        }
    }

    var body: some View {
        VStack(spacing: 0) {
            HStack(spacing: 6) {
                ForEach(0...last, id: \.self) { i in
                    Capsule().fill(i <= step ? Color.accentColor : Color.secondary.opacity(0.3))
                        .frame(height: 4)
                }
            }
            .padding(.horizontal, 30)
            .padding(.top, 20)
            .accessibilityElement()
            .accessibilityLabel("Step \(step + 1) of \(last + 1)")

            ScrollView {
                VStack(spacing: 18) { page }
                    .padding(30)
                    .frame(maxWidth: .infinity)
            }
            Divider()
            HStack {
                if step > 0 { Button("Back") { step -= 1 } }
                Spacer()
                if step == 0 { Button("Skip Guide") { m.finishGuide() } }
                Button(step == 0 ? "Start" : step == last ? "Finish" : done ? "Continue" : "Skip for Now") {
                    if step == last { m.finishGuide() } else { step += 1 }
                }
                .buttonStyle(.borderedProminent)
                .keyboardShortcut(.defaultAction)
            }
            .controlSize(.large)
            .padding(16)
        }
    }

    @ViewBuilder private var page: some View {
        switch step {
        case 0:
            heading("lock", "Welcome to ConvenLock", "Lock your Mac with your voice and unlock it with your face. Setting it up takes about two minutes.")
            VStack(alignment: .leading, spacing: 14) {
                point("faceid", "Save your face", "Choose face only, or face with one or two hands.")
                point("key", "Let it unlock your Mac", "Save your Mac password and allow Accessibility once.")
                point("mic", "Teach it your voice", "Pick a phrase and say it five times.")
            }
            note("This is for convenience, not strong security. A photo or recording may fool it, so keep your password and Touch ID as a backup.")
        case 1:
            heading("faceid", "Save your face", "Only this face will unlock your Mac.")
            VStack(alignment: .leading, spacing: 14) {
                number(1, "Click Set Up Face and allow the camera.")
                number(2, "Choose face only, one hand or two hands. A hand gesture is safer than face only.")
                number(3, "Hold still. It counts down from 3 and takes the picture by itself.")
                number(4, "Check the picture, then click Save.")
            }
            Button(m.hasFace ? "Change Face…" : "Set Up Face…") { m.openRecorder() }.controlSize(.large)
            asks([("Camera", "Allow")])
            state(m.hasFace, "Your face is saved")
        case 2:
            heading("key", "Let it unlock your Mac", "macOS has no face unlock for apps, so ConvenLock types your password for you.")
            VStack(alignment: .leading, spacing: 14) {
                number(1, "Save the password you use to log in. It stays in your Mac's Keychain.")
                number(2, "Click Allow Accessibility, then Open System Settings.")
                number(3, "Turn on the switch next to ConvenLock. macOS may ask for your password or Touch ID.")
            }
            HStack {
                Button("Save Password…") { m.savePassword() }
                Button("Allow Accessibility…") { m.allowTyping() }.disabled(m.canType)
            }
            .controlSize(.large)
            asks([("Controlling this computer", "Open System Settings"),
                  ("Using your saved password in the keychain", "Always Allow")])
            state(m.hasPassword, "Password saved")
            state(m.canType, "Accessibility allowed")
        case 3:
            heading("mic", "Teach it your voice", "Say your phrase and the Mac locks. Other voices are ignored.")
            VStack(alignment: .leading, spacing: 14) {
                number(1, "Type a phrase you would not say by accident.")
                number(2, "Click Teach My Voice and allow the microphone and speech recognition.")
                number(3, "Click Record and say your phrase. Do this five times.")
            }
            TextField("Lock phrase", text: $phrase, prompt: Text("please lock the mac"))
                .textFieldStyle(.roundedBorder).controlSize(.large).frame(width: 280)
            PhraseAdvice(phrase: phrase)
            Button(m.voiceSamples.isEmpty ? "Teach My Voice…" : "Teach Again…") {
                if m.savePhrase(phrase) { m.teachVoice() }
            }
            .controlSize(.large)
            asks([("Microphone", "Allow"), ("Speech recognition", "Allow")])
            state(!m.voiceSamples.isEmpty, "Your voice is saved")
        default:
            heading("checkmark.circle", "How to use it", "ConvenLock keeps working when you close its window.")
            VStack(alignment: .leading, spacing: 14) {
                point("mic", "To lock", m.howToLock)
                point("faceid", "To unlock", m.handsWanted == 0 ? "Press any key and look at the camera."
                      : "Look at the camera and hold the same gesture you saved.")
                point("menubar.rectangle", "Lock icon", "Find it at the top right of your screen to open, turn off or quit ConvenLock.")
                point("square.grid.2x2", "Lock apps too", "Open the App Lock tab to choose apps, and PIN & Settings to set a PIN.")
                point("clock.arrow.circlepath", "If it doesn't unlock", "Use your password or Touch ID, then look under Recent activity to see why.")
            }
            Toggle("Start ConvenLock every time I log in", isOn: Binding(
                get: { m.atLogin }, set: { m.setLogin($0) }))
                .toggleStyle(.switch)
            note("Keep this on. After a restart, type your Mac password once. After that, your face and voice work by themselves.")
        }
    }

    private func heading(_ icon: String, _ title: String, _ text: String) -> some View {
        VStack(spacing: 10) {
            Image(systemName: icon).font(.system(size: 44, weight: .light)).foregroundStyle(Color.accentColor)
                .frame(height: 56)
            Text(title).font(.title.bold())
            Text(text).foregroundStyle(.secondary)
        }
        .multilineTextAlignment(.center)
    }

    private func point(_ icon: String, _ title: String, _ text: String) -> some View {
        HStack(alignment: .top, spacing: 12) {
            Image(systemName: icon).font(.title3).foregroundStyle(Color.accentColor).frame(width: 28)
            VStack(alignment: .leading, spacing: 2) {
                Text(title).font(.headline)
                Text(text).foregroundStyle(.secondary).fixedSize(horizontal: false, vertical: true)
            }
            Spacer(minLength: 0)
        }
    }

    private func number(_ n: Int, _ text: String) -> some View {
        HStack(alignment: .firstTextBaseline, spacing: 10) {
            Text("\(n).").bold().foregroundStyle(Color.accentColor).frame(width: 20, alignment: .trailing)
            Text(text).fixedSize(horizontal: false, vertical: true)
            Spacer(minLength: 0)
        }
    }

    // The questions macOS will show at this step, and the button to click
    private func asks(_ questions: [(about: String, button: String)]) -> some View {
        VStack(alignment: .leading, spacing: 10) {
            Label("macOS will ask you", systemImage: "hand.raised.fill").font(.headline)
            ForEach(questions, id: \.about) { item in
                HStack {
                    Text(item.about).fixedSize(horizontal: false, vertical: true)
                    Spacer()
                    Text("Click").foregroundStyle(.secondary)
                    Text(item.button).bold().foregroundStyle(.white)
                        .padding(.horizontal, 10).padding(.vertical, 4)
                        .background(Color.accentColor, in: RoundedRectangle(cornerRadius: 7))
                }
            }
            Text("If you see Always Allow, choose it, so macOS does not ask again. Don't choose Don't Allow or Deny, or this step won't work.")
                .font(.caption).foregroundStyle(.secondary).fixedSize(horizontal: false, vertical: true)
        }
        .padding(14)
        .background(Color.secondary.opacity(0.12), in: RoundedRectangle(cornerRadius: 10))
    }

    @ViewBuilder private func state(_ yes: Bool, _ text: String) -> some View {
        if yes { Label(text, systemImage: "checkmark.circle.fill").foregroundStyle(.green) }
    }

    private func note(_ text: String) -> some View {
        Text(text).font(.callout).foregroundStyle(.secondary).multilineTextAlignment(.center)
            .fixedSize(horizontal: false, vertical: true)
    }
}

// What each feature does, shown when someone clicks its info button
enum About {
    case face, voice, apps, pin, photo, listen, login

    var title: String {
        switch self {
        case .face: return "Face Unlock"
        case .voice: return "Voice Lock"
        case .apps: return "App Lock"
        case .pin: return "PIN and force-quit protection"
        case .photo: return "Intruder Photo"
        case .listen: return "When it listens"
        case .login: return "Launch at login"
        }
    }

    var lines: [String] {
        switch self {
        case .face: return ["Opens your Mac when it sees your face, and your hand gesture if you chose one.",
                            "The camera turns on only when your Mac is locked and you come back.",
                            "**Safer with a gesture:** a photo may fool face only.",
                            "**If it doesn't see you:** Touch ID and your Mac password always work. After a restart, macOS asks for your password once."]
        case .voice: return ["Locks your Mac when you say your phrase. Pause, say only the phrase, then pause.",
                             "**If someone else says it:** a voice can only lock your Mac, never open it.",
                             "**Private:** sound is checked on this Mac and never saved."]
        case .apps: return ["A locked app opens only with your face and gesture, or your PIN.",
                            "**It locks again** when you quit it, leave it for 5 minutes, or unlock your Mac without your face.",
                            "**If someone force quits ConvenLock** to get in, your Mac locks.",
                            "**Web apps:** the same website in a normal browser tab is not locked. Notifications can still show."]
        case .pin: return ["Six numbers, asked before anyone can open, turn off or quit ConvenLock.",
                           "**Forgot it?** Reset it with Touch ID or your Mac password.",
                           "**If someone force quits ConvenLock,** your Mac locks and ConvenLock starts again. After three times in ten minutes it stays closed and tells you.",
                           "It keeps friends and family out. A Mac expert may still find a way around it."]
        case .photo: return ["Takes a photo when someone types a wrong PIN 3 times, or fails the face check on a locked app or, twice, on your locked Mac.",
                             "**You see** what they tried, with the date and time, on the Home tab.",
                             "**Photos delete themselves** after 24 hours, unless you click Save.",
                             "**Private:** photos stay on this Mac. If it sees your own face, it keeps no photo."]
        case .listen: return ["**All the time:** just say your phrase. It checks that the voice is yours. Estimated at about \(Estimate.text(Estimate.total(true))) of a full battery in 10 hours, or 1% to 5%.",
                              "**After the shortcut:** the microphone stays off until you press it. The right words are enough, from any voice. Estimated at about \(Estimate.text(Estimate.total(false)))."]
        case .login: return ["Keep this on, or nothing is protected after a restart.",
                             "After a restart, type your Mac password once. Then your face and voice work by themselves."]
        }
    }
}

struct InfoButton: View {
    let about: About
    @State private var open = false

    var body: some View {
        Button { open.toggle() } label: {
            Label("How it works", systemImage: "info.circle")
                .font(.caption.weight(.medium)).foregroundStyle(Color.accentColor)
                .padding(.horizontal, 8).padding(.vertical, 3)
                .background(Color.accentColor.opacity(0.14), in: Capsule())
                .fixedSize()
        }
            .buttonStyle(.plain)
            .accessibilityLabel("About \(about.title)")
            .popover(isPresented: $open, arrowEdge: .bottom) {
                VStack(alignment: .leading, spacing: 8) {
                    Text(about.title).font(.headline)
                    ForEach(about.lines, id: \.self) { line in
                        Text(LocalizedStringKey(line)).font(.callout).fixedSize(horizontal: false, vertical: true)
                    }
                }
                .padding(16)
                .frame(width: 320, alignment: .leading)
            }
    }
}

struct MainView: View {
    @ObservedObject var m: Monitor
    @ObservedObject private var guardian = AppGuard.shared
    @ObservedObject private var intruders = Intruders.shared
    @ObservedObject private var hints = HintPanel.shared
    @ObservedObject private var updates = Updates.shared
    @State private var phrase = Monitor.shared.phrase
    @State private var tab = Tab.home
    @Namespace private var tabSpace
    @State private var showTerms = false
    @State private var showUsage = false
    @State private var showTour = false
    @State private var showMaker = false
    @State private var confirmErase = false
    @State private var confirmLogin = false
    @State private var showAll = false
    @State private var checked = Date()  // refreshes the permission list
    private let clock = Timer.publish(every: 2, tolerance: 1, on: .main, in: .common).autoconnect()

    var body: some View {
        Group {
            if m.guiding { GuideView(m: m).id(m.guiding) } else { main(checked) }
        }
        .frame(width: 520, height: 760)
        .overlay(alignment: .bottom) {
            if let hint = hints.hint {
                HintView(hint: hint)
                    .padding(.horizontal, 16)
                    .padding(.bottom, 68)  // above the buttons at the bottom
                    .transition(.move(edge: .bottom).combined(with: .opacity))
            }
        }
        .animation(.spring(duration: 0.4, bounce: 0.3), value: hints.hint)
        .onReceive(clock) { time in
            if NSApp.isActive { checked = time }
        }
        .onReceive(NotificationCenter.default.publisher(for: NSApplication.didBecomeActiveNotification)) { _ in
            checked = Date()
        }
        .sheet(isPresented: $showTerms) { TermsView() }
        .sheet(isPresented: $showUsage) { usageDetails }
        .sheet(isPresented: $showTour, onDismiss: pointOutInfo) { TourView() }
        .sheet(isPresented: Binding(get: { m.teaching }, set: { if !$0 { m.closeTeaching() } })) {
            TeachVoiceView(m: m)
        }
        .alert("Turn off Launch at login?", isPresented: $confirmLogin) {
            Button("Turn Off", role: .destructive) { m.setLogin(false) }
            Button("Cancel", role: .cancel) {}
        } message: {
            Text("After a restart, face unlock and voice lock will not work until you open ConvenLock yourself.")
        }
        .alert("Erase everything ConvenLock saved?", isPresented: $confirmErase) {
            Button("Erase", role: .destructive) { m.eraseEverything() }
            Button("Cancel", role: .cancel) {}
        } message: {
            Text("This removes your saved face, gesture, voice, password, photos and activity from this Mac.")
        }
    }

    enum Tab: String, CaseIterable {
        case home = "Home", mac = "Lock & Unlock", apps = "App Lock", settings = "PIN & Settings"

        var icon: String {
            switch self {
            case .home: return "house"
            case .mac: return "faceid"
            case .apps: return "square.grid.2x2"
            case .settings: return "gearshape"
            }
        }

        // One plain sentence at the top of each tab
        var purpose: String {
            switch self {
            case .home: return ""
            case .mac: return "Say your phrase to lock this Mac. Show your face to open it."
            case .apps: return "Choose apps that only you can open."
            case .settings: return "Stop other people from turning ConvenLock off."
            }
        }
    }

    // An icon and a name for each part, with a highlight that slides to the chosen one
    private var tabBar: some View {
        HStack(spacing: 4) {
            ForEach(Tab.allCases, id: \.self) { item in
                Button {
                    withAnimation(.snappy(duration: 0.25)) { tab = item }
                } label: {
                    VStack(spacing: 4) {
                        Image(systemName: item.icon).font(.system(size: 22)).frame(height: 26)
                        Text(item.rawValue).font(.callout.weight(.medium)).lineLimit(1)
                    }
                    .foregroundStyle(tab == item ? Color.accentColor : Color.secondary)
                    .frame(maxWidth: .infinity)
                    .padding(.vertical, 10)
                    .background {
                        if tab == item {
                            RoundedRectangle(cornerRadius: 9).fill(Color.accentColor.opacity(0.15))
                                .matchedGeometryEffect(id: "tab", in: tabSpace)
                        }
                    }
                    .contentShape(Rectangle())
                }
                .buttonStyle(.plain)
                .accessibilityAddTraits(tab == item ? .isSelected : [])
            }
        }
        .padding(.horizontal, 14)
        .padding(.top, 10)
    }

    private func main(_ time: Date) -> some View {
        VStack(spacing: 0) {
            tabBar
            if tab != .home {
                Text(tab.purpose).font(.title3.weight(.medium)).multilineTextAlignment(.center)
                    .padding(.horizontal, 20).padding(.top, 14)
            }
            Form {
                switch tab {
                case .home:
                    badge
                    if let version = updates.newest {
                        Section {
                            LabeledContent("Version \(version) is available") {
                                Button("Download…") { updates.openPage() }.buttonStyle(.borderedProminent)
                            }
                        }
                    }
                    if !intruders.list.isEmpty {
                        Section("Someone tried to get in") {
                            ForEach(intruders.list) { IntruderRow(item: $0) }
                        }
                    }
                    protections
                    missing(time)
                    recent
                case .mac:
                    faceUnlock
                    voiceLock
                case .apps:
                    appLock
                case .settings:
                    security
                    options
                }
            }
            .formStyle(.grouped)
            .id(tab)
            .transition(.opacity)
            Divider()
            footer
        }
        .onChange(of: m.phrase) { phrase = m.phrase }
        .onAppear {
            phrase = m.phrase
            // The tour opens by itself once
            guard !UserDefaults.standard.bool(forKey: "toured") else { return }
            UserDefaults.standard.set(true, forKey: "toured")
            showTour = true
        }
    }

    private func pointOutInfo() {
        guard hints.hint == nil, !UserDefaults.standard.bool(forKey: "toldInfo") else { return }
        UserDefaults.standard.set(true, forKey: "toldInfo")
        HintPanel.post(.info)
    }

    // Part of the list, so it scrolls away with everything else
    private var badge: some View {
        Section {
            VStack(spacing: 6) {
                Image(systemName: m.enabled ? "lock" : "lock.slash")
                    .font(.system(size: 38, weight: .light))
                Text("ConvenLock").font(.title2.bold())
                Text(m.status).foregroundStyle(.secondary).multilineTextAlignment(.center)
                Button { showTour = true } label: { Label("See what it can do", systemImage: "play.circle") }
                    .controlSize(.large).padding(.top, 4)
            }
            .frame(maxWidth: .infinity)
            .listRowBackground(Color.clear)
        }
    }

    @ViewBuilder private func missing(_ time: Date) -> some View {
        let needs = m.unfinished.filter { $0.id == "login" } + m.needs
        if !needs.isEmpty {
            Section("Finish setting up") {
                ForEach(needs) { need in
                    HStack {
                        Image(systemName: "exclamationmark.circle.fill").foregroundStyle(.orange)
                        VStack(alignment: .leading, spacing: 2) {
                            Text(need.title)
                            Text(need.detail).font(.callout).foregroundStyle(.secondary)
                        }
                        Spacer()
                        Button(need.button, action: need.action)
                    }
                }
            }
        }
    }

    // Everything it protects, side by side. The info buttons hold the details.
    private var protections: some View {
        Section("What protects your Mac") {
            row("faceid", "Face Unlock", .face, m.hasFace,
                m.hasFace ? "Your face opens this Mac" : "Open your Mac with your face",
                m.hasFace ? "Change…" : "Set Up…") { m.openRecorder() }
            row("waveform", "Voice Lock", .voice, m.voice && !m.voiceSamples.isEmpty,
                m.voiceSamples.isEmpty ? "Lock your Mac with a phrase"
                : m.alwaysListen ? "Say \u{201C}\(m.phrase)\u{201D}" : "Press \(m.shortcutName), then speak",
                m.voiceSamples.isEmpty ? "Teach…" : "Options") {
                if m.voiceSamples.isEmpty { m.teachVoice() } else { withAnimation { tab = .mac } }
            }
            row("square.grid.2x2", "App Lock", .apps, !guardian.apps.isEmpty,
                guardian.apps.isEmpty ? "Lock apps, such as Photos"
                : guardian.apps.count == 1 ? "1 app is locked" : "\(guardian.apps.count) apps are locked",
                guardian.apps.isEmpty ? "Choose…" : "Options") { withAnimation { tab = .apps } }
            row("number", "PIN", .pin, CodeLock.isSet,
                CodeLock.isSet ? "Guards ConvenLock itself" : "Stop others from turning this off",
                CodeLock.isSet ? "Options" : "Set…") {
                if CodeLock.isSet { withAnimation { tab = .settings } } else { CodeLock.choose() }
            }
            row("camera", "Intruder Photo", .photo, intruders.on,
                intruders.on ? "Takes a photo of wrong tries" : "See who tried to get in",
                intruders.on ? "Turn Off" : "Turn On") { setPhotos(!intruders.on) }
        }
    }

    private func setPhotos(_ on: Bool) {
        if on { m.askForCamera { Intruders.shared.set(true) } }
        else if CodeLock.ask("To turn off Intruder Photo") { Intruders.shared.set(false) }
    }

    private func row(_ icon: String, _ title: String, _ about: About, _ on: Bool, _ detail: String,
                     _ button: String, _ act: @escaping () -> Void) -> some View {
        HStack(spacing: 12) {
            Image(systemName: icon).font(.title2).frame(width: 30)
                .foregroundStyle(on ? Color.green : Color.secondary)
            VStack(alignment: .leading, spacing: 2) {
                HStack(spacing: 6) {
                    Text(title).font(.headline)
                    InfoButton(about: about)
                }
                Text(detail).font(.callout).foregroundStyle(.secondary).lineLimit(1)
            }
            Spacer(minLength: 8)
            if on { Button(button, action: act) } else { Button(button, action: act).buttonStyle(.borderedProminent) }
        }
        .padding(.vertical, 5)
    }

    private func header(_ title: String, _ about: About) -> some View {
        HStack(spacing: 6) {
            Text(title)
            InfoButton(about: about)
        }
    }

    private var usageDetails: some View {
        VStack(spacing: 0) {
            Text("Usage Details").font(.title2.bold()).padding(.top, 20)
            Form { usage }.formStyle(.grouped)
            HStack {
                Spacer()
                Button("Done") { showUsage = false }.keyboardShortcut(.defaultAction)
            }
            .padding(16)
        }
        .frame(width: 420, height: 540)
    }

    private var usage: some View {
        Group {
            Section("Estimated battery use in 10 hours") {
                LabeledContent("Total with your settings") {
                    Text("about \(Estimate.text(Estimate.total(m.alwaysListen && m.voice)))").bold()
                }
                LabeledContent("Likely range", value: m.alwaysListen && m.voice ? "1% to 5%" : "0.1% to 1%")
                tip("An estimate for a 14-inch MacBook Pro, as part of a full battery. Your Mac may use more or less.")
            }
            Section("Where it goes") {
                if m.alwaysListen && m.voice {
                    LabeledContent("Listening in a quiet room", value: Estimate.text(Estimate.quiet))
                    LabeledContent("Checking voices around you", value: Estimate.text(Estimate.voices))
                } else {
                    LabeledContent("Listening after the shortcut", value: Estimate.text(0))
                }
                LabeledContent("Unlocking your Mac 20 times", value: Estimate.text(Estimate.mac))
                LabeledContent("Opening locked apps 30 times", value: Estimate.text(Estimate.apps))
                LabeledContent("App Lock and helper, waiting", value: Estimate.text(Estimate.waiting))
                tip("Locking more apps does not use more battery.")
            }
            if m.alwaysListen && m.voice {
                Section("Use less") {
                    LabeledContent("With the shortcut, about \(Estimate.text(Estimate.total(false))) in total") {
                        Button("Change…") {
                            showUsage = false
                            withAnimation { tab = .mac }
                        }
                    }
                }
            }
        }
    }

    private var faceUnlock: some View {
        Section {
            LabeledContent("Unlocks with") {
                Text(!m.hasFace ? "Not set up" : m.handsWanted == 0 ? "Face only"
                     : m.handsWanted == 1 ? "Face and one hand" : "Face and two hands")
                    .foregroundStyle(.secondary)
                Button(m.hasFace ? "Change…" : "Set Up…") { m.openRecorder() }
            }
            Toggle("Unlock when I'm recognized", isOn: Binding(
                get: { m.auto && m.hasFace }, set: { $0 && !m.hasFace ? m.openRecorder() : m.setAuto($0) }))
            if m.hasFace && m.handsWanted == 0 {
                warning("Face only is the weakest choice. A photo of you may unlock your Mac. Add a hand gesture to make it safer.")
            }
            LabeledContent("Mac password") {
                Text(m.hasPassword ? "Saved" : "Not saved").foregroundStyle(.secondary)
                Button(m.hasPassword ? "Change…" : "Save…") { m.savePassword() }
            }
            tip("If you change your Mac password, save the new one here too.")
        } header: { header("Face unlock", .face) }
    }

    private func savePhrase() {
        if m.savePhrase(phrase) { phrase = m.phrase }
    }

    // The lock phrase is highlighted: black on white in dark mode, white on black in light mode
    private var lastHeard: AttributedString {
        guard !m.lastWords.isEmpty else { return AttributedString("Nothing yet") }
        var text = AttributedString(m.lastWords)
        if m.lastMatched {
            let part = text.range(of: m.phrase) ?? text.startIndex..<text.endIndex
            text[part].backgroundColor = Color.primary
            text[part].foregroundColor = Color(nsColor: .windowBackgroundColor)
        }
        return text
    }

    private func warning(_ text: String) -> some View {
        Label(text, systemImage: "exclamationmark.triangle.fill")
            .font(.callout).foregroundStyle(.orange).fixedSize(horizontal: false, vertical: true)
    }

    private func tip(_ text: String) -> some View {
        Text(text).font(.callout).foregroundStyle(.secondary).fixedSize(horizontal: false, vertical: true)
    }

    private var voiceLock: some View {
        Section {
            LabeledContent("Lock phrase") {
                // Left aligned in a visible box, so spaces show as you type them
                TextField("Lock phrase", text: $phrase, prompt: Text("please lock the mac"))
                    .labelsHidden()
                    .textFieldStyle(.roundedBorder)
                    .multilineTextAlignment(.leading)
                    .frame(width: 200)
                    .onSubmit(savePhrase)
                Button("Save", action: savePhrase)
                    .disabled(PhraseListener.words(phrase) == m.phrase)
            }
            if PhraseListener.words(phrase) != m.phrase { PhraseAdvice(phrase: phrase) }
            LabeledContent("Your voice") {
                Text(m.voiceSamples.isEmpty ? "Not saved" : "Saved").foregroundStyle(.secondary)
                Button(m.voiceSamples.isEmpty ? "Teach…" : "Teach Again…") { m.teachVoice() }
            }
            Toggle("Lock when I say the phrase", isOn: Binding(
                get: { m.voice && !m.voiceSamples.isEmpty }, set: { m.setVoice($0) }))
            if m.voice && !m.voiceSamples.isEmpty {
                Picker(selection: Binding(get: { m.alwaysListen }, set: { m.setAlwaysListen($0) })) {
                    Text("All the time").tag(true)
                    Text("After I press the shortcut").tag(false)
                } label: { header("Listen", .listen) }
                if m.alwaysListen {
                    Toggle("Pause voice lock on battery", isOn: Binding(
                        get: { m.pauseOnBattery }, set: { m.setPauseOnBattery($0) }))
                } else {
                    Picker("Shortcut", selection: Binding(
                        get: { m.shortcut }, set: { m.setShortcut($0) })) {
                        ForEach(Shortcut.choices, id: \.key) { Text($0.name).tag($0.key) }
                    }
                }
                LabeledContent("Microphone", value: m.voiceState)
                LabeledContent("Last heard") {
                    Text(lastHeard)
                        .font(.body.bold()).multilineTextAlignment(.trailing)
                }
                LabeledContent("Result") {
                    Text(m.lastSound).foregroundStyle(.secondary).multilineTextAlignment(.trailing)
                }
            }
        } header: { header("Voice lock", .voice) }
    }

    private var appLock: some View {
        Section {
            ForEach(guardian.apps, id: \.self) { id in
                LabeledContent {
                    Button("Remove") { guardian.removeApp(id) }
                } label: {
                    HStack {
                        Image(nsImage: AppGuard.icon(id)).resizable().frame(width: 22, height: 22)
                        Text(AppGuard.name(id))
                    }
                }
            }
            LabeledContent(guardian.apps.isEmpty ? "No locked apps" : "Lock another app") {
                Button("Add App…") { guardian.addApps() }
                if FileManager.default.fileExists(atPath: AppGuard.webApps.path) {
                    Button("Add Web App…") { guardian.addApps(from: AppGuard.webApps) }
                }
            }
        } header: { header("App Lock", .apps) }
    }

    private var security: some View {
        Section {
            LabeledContent("6-digit PIN") {
                Text(CodeLock.isSet ? "On" : "Off").foregroundStyle(.secondary)
                Button(CodeLock.isSet ? "Change…" : "Set…") { CodeLock.choose() }
                if CodeLock.isSet {
                    Button("Turn Off…") { if CodeLock.ask("To turn off the PIN") { CodeLock.remove() } }
                }
            }
        } header: { header("PIN", .pin) }
    }

    private var options: some View {
        Section("App settings") {
            Toggle("Enable ConvenLock", isOn: Binding(
                get: { m.enabled }, set: { m.setEnabled($0) }))
            if !m.enabled { warning("Face unlock and voice lock do not work while this is off.") }
            Toggle(isOn: Binding(
                get: { m.atLogin }, set: { if $0 { m.setLogin(true) } else { confirmLogin = true } })) {
                header("Launch at login", .login)
            }
            LabeledContent("Lock this Mac") {
                Button("Lock Now") { m.lockMac() }
            }
            Toggle("Check for updates once a day", isOn: Binding(
                get: { updates.on }, set: { updates.set($0) }))
            LabeledContent("Version \(Updates.current)") {
                Button("Check Now") { updates.check(asked: true) }
            }
            LabeledContent("What it can do") {
                Button("Show…") { showTour = true }
            }
            LabeledContent("Setup guide") {
                Button("Show…") { m.guiding = true }
            }
            LabeledContent("Saved data") {
                Button("Erase…") { confirmErase = true }
            }
        }
    }

    private var recent: some View {
        Section {
            if m.activity.isEmpty {
                Text("Locks and unlocks will appear here").foregroundStyle(.secondary)
            }
            ForEach(showAll ? m.activity : Array(m.activity.prefix(3))) { item in
                HStack(alignment: .top) {
                    Image(systemName: item.good ? "checkmark.circle" : "exclamationmark.circle")
                        .foregroundStyle(item.good ? .green : .orange)
                    VStack(alignment: .leading, spacing: 2) {
                        Text(item.title)
                        Text(item.detail).font(.caption).foregroundStyle(.secondary)
                        Text(item.time).font(.caption).foregroundStyle(.secondary)
                    }
                }
            }
            if m.activity.count > 3 {
                Button(showAll ? "Show Less" : "Show All (\(m.activity.count))") { showAll.toggle() }
                    .buttonStyle(.link)
                    .frame(maxWidth: .infinity)
            }
        } header: {
            HStack {
                Text("Recent activity")
                Spacer()
                if !m.activity.isEmpty {
                    Button("Clear") { m.clearActivity() }.buttonStyle(.link)
                }
            }
        }
    }

    private var footer: some View {
        ZStack {
            Button { showMaker.toggle() } label: {
                VStack(spacing: 0) {
                    Text("Made by").font(.caption).foregroundStyle(.secondary)
                    Signature(size: 20)
                }
                .contentShape(Rectangle())
            }
            .buttonStyle(.plain)
            .help("Why I made this")
            .accessibilityLabel("Made by Manav Swarnkar. Open a note from him")
            .popover(isPresented: $showMaker, arrowEdge: .top) { MakerNote() }
            HStack {
                Button("T&C") { showTerms = true }
                    .controlSize(.small)
                    .help("Terms and conditions")
                    .accessibilityLabel("Terms and conditions")
                Button("Usage Details") { showUsage = true }
                    .controlSize(.small)
                    .help("How much battery ConvenLock uses")
                Spacer()
                Button("Quit") { NSApp.terminate(nil) }
            }
        }
        .padding(.horizontal, 16)
        .padding(.vertical, 8)
    }
}

// The whole app in seven short pages
struct TourView: View {
    @Environment(\.dismiss) private var dismiss
    @State private var page = 0

    private let pages: [(icon: String, title: String, text: String, more: String)] = [
        ("waveform", "Say it. Your Mac locks.",
         "Walking away? Say your secret phrase, and your Mac locks.",
         "Other voices can't open your Mac. A voice can only lock it."),
        ("faceid", "Look at it. Your Mac opens.",
         "Come back and look at the camera. It knows your face.",
         "Add a hand sign to make it safer. A photo has no hand sign."),
        ("square.grid.2x2", "Lock your apps too.",
         "Choose an app, such as Photos. Only your face or your PIN opens it.",
         "Now you can let someone use your Mac, and your locked apps stay closed."),
        ("number", "Set a secret PIN.",
         "Six numbers that only you know. Without them, nobody can turn ConvenLock off or quit it.",
         "Forgot it? Reset it with Touch ID or your Mac password."),
        ("shield", "Someone tries to cheat?",
         "If someone force quits ConvenLock, your Mac locks and ConvenLock starts again.",
         "This works when you have set a PIN."),
        ("camera", "See who tried.",
         "Turn on Intruder Photo. If someone tries to get in, it takes their photo and tells you what they tried.",
         "The photo deletes itself after 24 hours, unless you save it."),
        ("key", "You can always get in.",
         "If your face or voice doesn't work, use Touch ID or your Mac password.",
         "ConvenLock keeps friends and family out. It is not made to stop an expert.")
    ]

    var body: some View {
        VStack(spacing: 0) {
            VStack(spacing: 16) {
                Image(systemName: pages[page].icon)
                    .font(.system(size: 54, weight: .light)).foregroundStyle(Color.accentColor)
                    .frame(width: 120, height: 120)
                    .background(Color.accentColor.opacity(0.12), in: Circle())
                Text(pages[page].title).font(.title.bold())
                Text(pages[page].text).font(.title3)
                Text(pages[page].more).font(.callout).foregroundStyle(.secondary)
            }
            .multilineTextAlignment(.center)
            .fixedSize(horizontal: false, vertical: true)
            .padding(.horizontal, 30)
            .frame(maxWidth: .infinity, maxHeight: .infinity)
            .id(page)
            .transition(.opacity)

            HStack(spacing: 7) {
                ForEach(pages.indices, id: \.self) { i in
                    Circle().fill(i == page ? Color.accentColor : Color.secondary.opacity(0.3)).frame(width: 7, height: 7)
                }
            }
            .accessibilityElement()
            .accessibilityLabel("Page \(page + 1) of \(pages.count)")

            HStack {
                if page > 0 {
                    Button("Back") { withAnimation { page -= 1 } }
                } else {
                    Button("Skip") { dismiss() }
                }
                Spacer()
                Button(page == pages.count - 1 ? "Done" : "Next") {
                    if page == pages.count - 1 { dismiss() } else { withAnimation { page += 1 } }
                }
                .buttonStyle(.borderedProminent)
                .keyboardShortcut(.defaultAction)
            }
            .controlSize(.large)
            .padding(18)
        }
        .frame(width: 440, height: 460)
    }
}

// Manav's name, in simple handwriting
struct Signature: View {
    let size: CGFloat

    var body: some View {
        Text("Manav Swarnkar")
            .font(.custom("BradleyHandITCTT-Bold", size: size))
            .foregroundStyle(Color.accentColor)
            .lineLimit(1).fixedSize()
            .padding(.horizontal, 4)
    }
}

// A short note from the maker. The signature writes itself.
struct MakerNote: View {
    @Environment(\.accessibilityReduceMotion) private var still
    @State private var signed = false

    var body: some View {
        VStack(alignment: .leading, spacing: 10) {
            Text("Why I made this").font(.title2.bold())
            Text("Macs don't have Face ID. I really wanted it on mine, so I just made it myself.")
            Text("Now I say my phrase and it locks. I come back, show my face, and it's open. No typing the password again and again.")
            Text("I liked it a lot, so I'm giving it to everyone, for free. Try it once, you'll get it.")
            Signature(size: 28)
                .mask(alignment: .leading) {
                    Rectangle().scaleEffect(x: signed ? 1 : 0, anchor: .leading)
                }
                .padding(.top, 4)
        }
        .fixedSize(horizontal: false, vertical: true)
        .padding(20)
        .frame(width: 320, alignment: .leading)
        .onAppear {
            withAnimation(still ? nil : .easeInOut(duration: 1.4).delay(0.3)) { signed = true }
        }
    }
}

struct TermsView: View {
    @Environment(\.dismiss) private var dismiss

    private let terms: [(title: String, text: String)] = [
        ("Using ConvenLock", "By using ConvenLock you agree to these terms. If you do not agree, quit the app and move it to the Trash."),
        ("What it does", "ConvenLock locks your Mac when it hears your phrase, and unlocks it when it sees your face, with or without a hand gesture, as you choose. To unlock, it types the Mac password you saved."),
        ("Convenience, not strong security", "Face, gesture and voice checks can make mistakes. A photo, a video, a recording or a person who looks or sounds like you may fool them. Using your face alone is the weakest choice. Do not rely on ConvenLock to protect sensitive information. Keep your password and Touch ID as a backup."),
        ("Your responsibility", "Use ConvenLock only on a Mac you own or are allowed to manage, and record only your own face and voice, or those of someone who has agreed. Check your employer's or school's rules before using it on their Mac."),
        ("Your data", "Everything stays on this Mac. Your password is kept in the macOS Keychain. Your face, gesture and voice are stored as numbers in the app's settings, and the activity list keeps the last 30 events. ConvenLock sends nothing to its developer. Once a day it asks GitHub for the newest version number, which you can turn off in PIN & Settings. If you set a 6-digit PIN, only a scrambled form of it is saved. You can delete it all with Erase in the app."),
        ("Camera and microphone", "The camera runs while you record, for short periods while the Mac is locked, and when you open an app that you chose to lock. The microphone runs while you teach your phrase, and while voice lock is on, the Mac is unlocked and its screen is awake. Only sounds that match your voice are turned into words, on this Mac. If you choose the shortcut instead, the microphone runs only from the shortcut until the Mac locks or you press it again, and what is said in that time is turned into words, whoever says it. Recordings are not saved. If you turn on Intruder Photo, the camera also takes a photo after wrong tries to get in. Photos stay on this Mac and are deleted after 24 hours, unless you save them. Tell people who share your Mac, and check your local rules about taking photos of others."),
        ("After a restart", "macOS always asks for your password after a restart, shutdown or logout. ConvenLock works only after you have logged in."),
        ("No warranty", "ConvenLock is provided as is, without any warranty. As far as the law allows, the developer is not liable for lost data, lost access, unauthorized access or any other damage that comes from using it."),
        ("Other people's work", "Face recognition uses FaceNet from facenet-pytorch (MIT License), trained on VGGFace2. Voice recognition uses the WeSpeaker ResNet34-LM model, trained on VoxCeleb, under CC BY 4.0, converted to Core ML."),
        ("Changes", "These terms may change in a new version of the app. The current terms are always shown here.")
    ]

    var body: some View {
        VStack(alignment: .leading, spacing: 12) {
            Text("Terms and Conditions").font(.title2.bold())
            ScrollView {
                VStack(alignment: .leading, spacing: 14) {
                    ForEach(terms, id: \.title) { item in
                        VStack(alignment: .leading, spacing: 3) {
                            Text(item.title).font(.headline)
                            Text(item.text).foregroundStyle(.secondary)
                                .fixedSize(horizontal: false, vertical: true)
                        }
                    }
                    Text("Made by Manav Swarnkar").foregroundStyle(.secondary)
                }
                .frame(maxWidth: .infinity, alignment: .leading)
            }
            HStack {
                Spacer()
                Button("Done") { dismiss() }.keyboardShortcut(.defaultAction)
            }
        }
        .padding(20)
        .frame(width: 420, height: 540)
    }
}

final class AppDelegate: NSObject, NSApplicationDelegate, NSWindowDelegate {
    static weak var shared: AppDelegate?
    private var window: NSWindow?

    func applicationDidFinishLaunching(_ notification: Notification) {
        AppDelegate.shared = self
        guard !openedFromInstaller() else { return }
        ejectInstaller()
        AppGuard.shared.start()
        _ = Intruders.shared  // deletes old photos
        Updates.shared.start()
        Helper.update()
        NSApp.setActivationPolicy(.regular)  // the Dock shows a dot for as long as the app runs
        // Stay quiet when macOS starts the app at login
        let event = NSAppleEventManager.shared().currentAppleEvent
        let atLogin = event?.paramDescriptor(forKeyword: AEKeyword(keyAEPropData))?.enumCodeValue
            == OSType(keyAELaunchedAsLogInItem)
        if !atLogin && !CommandLine.arguments.contains("--quiet") { showWindow() }
    }

    // Opened inside the .dmg: ask to install it first
    private func openedFromInstaller() -> Bool {
        let path = Bundle.main.bundlePath
        guard path.hasPrefix("/Volumes/") || path.contains("/AppTranslocation/") else { return false }
        let alert = NSAlert()
        alert.messageText = "Install ConvenLock first"
        alert.informativeText = "Drag ConvenLock into your Applications folder, then open it from there."
        alert.addButton(withTitle: "OK")
        NSApp.setActivationPolicy(.regular)
        NSApp.activate(ignoringOtherApps: true)
        alert.runModal()
        mayQuit = true
        NSApp.terminate(nil)
        return true
    }

    // The installer disk is no longer needed, so take it off the desktop
    private func ejectInstaller() {
        let volumes = FileManager.default.mountedVolumeURLs(includingResourceValuesForKeys: nil) ?? []
        for volume in volumes where volume.path.hasPrefix("/Volumes/ConvenLock") {
            try? NSWorkspace.shared.unmountAndEjectDevice(at: volume)
        }
    }

    // Opening the app again from Applications brings the window back
    func applicationShouldHandleReopen(_ sender: NSApplication, hasVisibleWindows: Bool) -> Bool {
        showWindow()
        return false
    }

    var windowIsOpen: Bool { NSApp.isActive && window?.isVisible == true }

    func applicationWillTerminate(_ notification: Notification) { Helper.stop() }

    // Quitting needs the code, but logging out, restarting and shutting down do not
    var mayQuit = false
    func applicationShouldTerminate(_ sender: NSApplication) -> NSApplication.TerminateReply {
        let why = AEKeyword(0x7768_793F)  // 'why?', set when macOS itself is closing apps
        let event = NSAppleEventManager.shared().currentAppleEvent
        if mayQuit || event?.attributeDescriptor(forKeyword: why) != nil
            || event?.paramDescriptor(forKeyword: why) != nil { return .terminateNow }
        return CodeLock.ask("To quit ConvenLock") ? .terminateNow : .terminateCancel
    }

    func showWindow() {
        guard window?.isVisible == true || CodeLock.ask("To open ConvenLock") else { return }
        if window == nil {
            let w = NSWindow(contentRect: NSRect(x: 0, y: 0, width: 520, height: 760),
                             styleMask: [.titled, .closable, .miniaturizable], backing: .buffered, defer: false)
            w.isReleasedWhenClosed = false
            w.title = "ConvenLock"
            w.contentView = NSHostingView(rootView: MainView(m: Monitor.shared))
            w.delegate = self
            w.center()
            window = w
        }
        NSApp.activate(ignoringOtherApps: true)
        window?.makeKeyAndOrderFront(nil)
    }

    // Pop-ups belong to the window, so they go away with it
    func windowWillClose(_ notification: Notification) {
        HintPanel.close()
        // Let go of the closed window, so it is not redrawn in the background
        DispatchQueue.main.async { MainActor.assumeIsolated {
            guard self.window?.isVisible == false, !Monitor.shared.teaching else { return }
            self.window = nil
        } }
    }
    func windowDidMiniaturize(_ notification: Notification) { HintPanel.close() }
}

// The same program starts in one of two ways: as the app, or as its small helper
@main
enum Start {
    static func main() {
        if CommandLine.arguments.contains("--helper") { Helper.run() } else { ConvenLockApp.main() }
    }
}

// Locks the Mac if ConvenLock is force quit. It has no window and uses no processor time:
// it sleeps on a pipe that macOS closes the moment the app is gone.
enum Helper {
    private static let goodbye = Data("bye".utf8)
    private static var helper: Process?
    private static var line: FileHandle?

    // In the helper
    static func run() {
        let last = FileHandle.standardInput.readDataToEndOfFile()  // waits here
        guard last != goodbye else { return }

        // Limits, so repeated crashes can never lock you out again and again:
        // one lock in five minutes, and after three stops in ten minutes the app stays closed
        let store = UserDefaults.standard
        let now = Date().timeIntervalSince1970
        let stops = (store.array(forKey: "stops") as? [Double] ?? []).filter { now - $0 < 600 } + [now]
        store.set(stops, forKey: "stops")
        let mayLock = now - store.double(forKey: "stopLock") > 300
        typealias LockCall = @convention(c) () -> Int32
        if mayLock, !screenIsLocked,
           let library = dlopen("/System/Library/PrivateFrameworks/login.framework/Versions/Current/login", RTLD_LAZY),
           let symbol = dlsym(library, "SACLockScreenImmediate") {
            store.set(now, forKey: "stopLock")
            _ = unsafeBitCast(symbol, to: LockCall.self)()
        }
        guard stops.count < 3 else {
            store.removeObject(forKey: "stops")
            CFUserNotificationDisplayNotice(
                0, kCFUserNotificationNoteAlertLevel, nil, nil, nil, "ConvenLock is off" as CFString,
                "It stopped three times in ten minutes, so it was not opened again. Face unlock, voice lock and App Lock are off until you open it." as CFString,
                "OK" as CFString)
            return
        }
        let open = Process()
        open.executableURL = URL(fileURLWithPath: "/usr/bin/open")
        open.arguments = ["-g", Bundle.main.bundlePath, "--args", "--quiet"]
        try? open.run()
        open.waitUntilExit()
    }

    // In the app: runs only while a PIN is set
    static func update() {
        guard CodeLock.isSet else { return stop() }
        guard helper == nil, let program = Bundle.main.executableURL else { return }
        signal(SIGPIPE, SIG_IGN)
        let pipe = Pipe()
        let made = Process()
        made.executableURL = program
        made.arguments = ["--helper"]
        made.standardInput = pipe
        made.terminationHandler = { _ in
            // Someone stopped the helper, so start another one
            Task { @MainActor in
                guard helper === made else { return }
                helper = nil
                line = nil
                try? await Task.sleep(for: .seconds(1))
                update()
            }
        }
        guard (try? made.run()) != nil else { return }
        helper = made
        line = pipe.fileHandleForWriting
    }

    // A normal quit, or the PIN was turned off
    static func stop() {
        helper = nil
        try? line?.write(contentsOf: goodbye)
        try? line?.close()
        line = nil
    }
}

struct ConvenLockApp: App {
    @NSApplicationDelegateAdaptor(AppDelegate.self) private var delegate
    @ObservedObject private var monitor = Monitor.shared
    @ObservedObject private var updates = Updates.shared

    var body: some Scene {
        MenuBarExtra("ConvenLock", systemImage: !monitor.enabled ? "lock.slash"
                     : monitor.needs.isEmpty ? "lock" : "lock.trianglebadge.exclamationmark") {
            if let version = updates.newest {
                Button("Update to \(version)\u{2026}") { updates.openPage() }
            }
            let missing = monitor.unfinished + monitor.needs
            if !missing.isEmpty {
                Section("Not finished yet") {
                    ForEach(missing) { need in
                        Button("\u{26A0} " + need.title + "\u{2026}") { AppDelegate.shared?.showWindow() }
                    }
                }
            }
            if monitor.voice {
                if monitor.summoned { Text("Listening for your phrase") }
                Text("Last heard: " + (monitor.lastWords.isEmpty ? "nothing yet"
                     : "\u{201C}\(monitor.lastWords.prefix(40))\u{201D}"))
            }
            if let last = monitor.activity.first { Text(last.short) }
            Text("After a restart, unlock once with your password")
            Button("Open ConvenLock") { AppDelegate.shared?.showWindow() }
            Button("Lock Now") { monitor.lockMac() }
            Button(monitor.enabled ? "Disable" : "Enable") {
                monitor.setEnabled(!monitor.enabled)
            }
            Button("Quit") { NSApp.terminate(nil) }
        }
    }
}
