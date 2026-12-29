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
import ApplicationServices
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

// MARK: Look of the app
// Every color in the window, worked out from the accent color for dark or light mode
struct Theme {
    typealias RGB = (r: Double, g: Double, b: Double)
    let dark: Bool
    private let deep: Double      // the hue of dark shades, so yellow turns gold and not brown
    private let strength: Double  // 0 for the gray accent color
    private let accent: RGB

    init(dark: Bool) {
        let color = NSColor.controlAccentColor.usingColorSpace(.sRGB) ?? .systemBlue
        let h = Double(color.hueComponent) * 360
        self.dark = dark
        accent = (Double(color.redComponent), Double(color.greenComponent), Double(color.blueComponent))
        strength = min(Double(color.saturationComponent) * 1.4, 1)
        switch h {
        case 15..<35: deep = h - 8
        case 35..<70: deep = h - 14
        case 70..<170: deep = h + 12
        case 170..<260: deep = h + 8
        default: deep = h - 4
        }
    }

    private static func hsb(_ h: Double, _ s: Double, _ b: Double) -> RGB {
        let x = (h.truncatingRemainder(dividingBy: 360) + 360).truncatingRemainder(dividingBy: 360) / 60
        let s = min(max(s, 0), 1), f = x - x.rounded(.down)
        let p = b * (1 - s), q = b * (1 - s * f), t = b * (1 - s * (1 - f))
        switch Int(x) {
        case 0: return (b, t, p)
        case 1: return (q, b, p)
        case 2: return (p, b, t)
        case 3: return (p, q, b)
        case 4: return (t, p, b)
        default: return (b, p, q)
        }
    }

    private static func mix(_ a: RGB, _ b: RGB, _ k: Double) -> RGB {
        (a.r + (b.r - a.r) * k, a.g + (b.g - a.g) * k, a.b + (b.b - a.b) * k)
    }

    private static func color(_ c: RGB) -> Color { Color(.sRGB, red: c.r, green: c.g, blue: c.b) }

    private static func contrast(_ a: RGB, _ b: RGB) -> Double {
        func light(_ c: RGB) -> Double {
            func line(_ v: Double) -> Double { v <= 0.03928 ? v / 12.92 : pow((v + 0.055) / 1.055, 2.4) }
            return 0.2126 * line(c.r) + 0.7152 * line(c.g) + 0.0722 * line(c.b)
        }
        let x = light(a), y = light(b)
        return (max(x, y) + 0.05) / (min(x, y) + 0.05)
    }

    // The Mac's own accent color. It changes only where it would be hard to see, such as yellow on white.
    private func readable(_ least: Double) -> RGB {
        let back = Self.gray(dark ? 0.215 : 0.95), end = Self.gray(dark ? 1 : 0)
        var color = accent
        for step in 1...40 where Self.contrast(color, back) < least {
            color = Self.mix(accent, end, Double(step) / 40)
        }
        return color
    }

    private static func gray(_ v: Double) -> RGB { (v, v, v) }
    private var inkColor: RGB { Self.gray(dark ? 1 : 0.1) }
    private var softColor: RGB { Self.gray(dark ? 0.76 : 0.36) }

    var ink: Color { Self.color(inkColor) }
    var soft: Color { Self.color(softColor) }
    var tint: Color { Self.color(readable(3)) }    // icons, buttons and the name
    var link: Color { Self.color(readable(4.5)) }  // small words
    var onTint: Color {
        Self.color(Self.contrast((1, 1, 1), readable(3)) >= 2.8 ? (1, 1, 1) : Self.hsb(deep, 0.6 * strength, 0.12))
    }
    var base: Color { Self.color(Self.gray(dark ? 0.09 : 0.945)) }
    var card: Color { Self.color(Self.gray(dark ? 0.16 : 1)) }
    var line: Color { Self.color(Self.gray(dark ? 0.26 : 0.88)) }
    var button: Color { Self.color(Self.gray(dark ? 0.25 : 1)) }
    var popup: Color { Self.color(Self.gray(dark ? 0.15 : 0.99)) }
    var inset: Color { Self.color(Self.gray(dark ? 0.215 : 0.95)) }
    var good: Color { Self.color(dark ? (0.435, 0.863, 0.549) : (0.106, 0.45, 0.22)) }
    var warn: Color { Self.color(dark ? (1, 0.72, 0.35) : (0.62, 0.31, 0)) }
    var shadow: Color { .black.opacity(dark ? 0.25 : 0.1) }
}

// The lock from the app's own icon
nonisolated struct LogoLock: Shape {
    func path(in rect: CGRect) -> Path {
        let k = min(rect.width / 130, rect.height / 176)
        let move = CGAffineTransform(translationX: rect.midX - 65 * k, y: rect.midY - 88 * k).scaledBy(x: k, y: k)
        var path = Path()
        path.addRoundedRect(in: CGRect(x: 5, y: 76, width: 120, height: 94), cornerSize: CGSize(width: 24, height: 24))
        path.move(to: CGPoint(x: 25, y: 76))
        path.addLine(to: CGPoint(x: 25, y: 46))
        path.addArc(center: CGPoint(x: 65, y: 46), radius: 40, startAngle: .degrees(180), endAngle: .degrees(0), clockwise: false)
        path.addLine(to: CGPoint(x: 105, y: 76))
        path.move(to: CGPoint(x: 65, y: 112))
        path.addLine(to: CGPoint(x: 65, y: 134))
        return path.applying(move)
    }
}

nonisolated enum MenuIcon {
    // For the menu bar, where macOS picks black or white
    enum Badge { case none, off, attention }
    static func image(_ badge: Badge) -> NSImage {
        let size = NSSize(width: 18, height: 18)
        let image = NSImage(size: size, flipped: true) { _ in
            guard let context = NSGraphicsContext.current?.cgContext else { return false }
            context.setLineCap(.round)
            context.setLineJoin(.round)
            context.setLineWidth(1.4)
            context.addPath(LogoLock().path(in: CGRect(x: 2, y: 1, width: 14, height: 16)).cgPath)
            context.strokePath()
            if badge == .off {
                context.move(to: CGPoint(x: 2, y: 2))
                context.addLine(to: CGPoint(x: 16, y: 16))
                context.strokePath()
            } else if badge == .attention {
                context.fillEllipse(in: CGRect(x: 13, y: 0.5, width: 5, height: 5))
            }
            return true
        }
        image.isTemplate = true
        return image
    }
}

// Keeps the colors in step with the Mac's accent color
final class Paint: ObservableObject {
    static let shared = Paint()
    @Published private var light = Theme(dark: false)
    @Published private var dark = Theme(dark: true)

    private init() {
        NotificationCenter.default.addObserver(
            forName: NSColor.systemColorsDidChangeNotification, object: nil, queue: .main) { [weak self] _ in
            MainActor.assumeIsolated {
                self?.light = Theme(dark: false)
                self?.dark = Theme(dark: true)
            }
        }
    }

    func theme(_ scheme: ColorScheme) -> Theme { scheme == .dark ? dark : light }
}

struct AppButton: ButtonStyle {
    let t: Theme
    var strong = false
    var height: CGFloat = 28
    var wide = false
    @Environment(\.isEnabled) private var enabled

    func makeBody(configuration: Configuration) -> some View {
        configuration.label
            .font(.system(size: 13, weight: .medium)).lineLimit(1)
            .foregroundStyle(strong ? t.onTint : t.ink)
            .padding(.horizontal, wide ? 6 : 12)
            .frame(maxWidth: wide ? .infinity : nil).frame(height: height)
            .background(strong ? t.tint : t.button, in: RoundedRectangle(cornerRadius: 8))
            .overlay(RoundedRectangle(cornerRadius: 8).stroke(t.line, lineWidth: strong ? 0 : 1))
            .shadow(color: t.dark ? .clear : .black.opacity(0.1), radius: 2, y: 1)
            .opacity(!enabled ? 0.45 : configuration.isPressed ? 0.7 : 1)
            .contentShape(Rectangle())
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
    var kept: Bool?  // saved for good; older versions did not have this
    var saved: Bool { kept ?? false }
    var ends: Date { date.addingTimeInterval(12 * 3600) }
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
    private static let own = "ConvenLock"
    static var purpose = "open ConvenLock"  // what a wrong PIN was typed for
    private static let store = UserDefaults.standard

    static var isSet: Bool { store.data(forKey: "codeHash") != nil }

    static func remove() {
        for key in ["codeHash", "codeSalt", "codeMisses", "codeWait", "misses", "waits"] { store.removeObject(forKey: key) }
        Helper.update()
        Monitor.shared.objectWillChange.send()
    }

    // Seconds left to wait after 5 wrong PINs. ConvenLock and each locked app count on their own.
    static func left(_ place: String) -> Int {
        let until = (store.dictionary(forKey: "waits") as? [String: Double])?[place] ?? 0
        return min(30, max(0, Int((until - Date().timeIntervalSince1970).rounded(.up))))
    }

    static func waitText(_ seconds: Int) -> String {
        "Too many wrong PINs. Try again in \(seconds) second\(seconds == 1 ? "" : "s")."
    }

    // true when the code is right, or when there is no code
    static func ask(_ reason: String) -> Bool {
        guard isSet else { return true }
        guard !asking, AppGuard.shared.target == nil else { return false }  // the cover of a locked app comes first
        asking = true
        defer { asking = false }
        purpose = reason.hasPrefix("To ") ? String(reason.dropFirst(3)) : reason
        var note = reason
        while true {
            switch prompt("Enter your ConvenLock PIN", note, ["OK", "Cancel", "Forgot PIN?"], submits: true, place: own) {
            case (.alertFirstButtonReturn, let code):
                guard let problem = check(code, own) else { return true }
                note = problem
            case (.alertThirdButtonReturn, _):
                guard ownerConfirms() else { continue }
                remove()
                Monitor.shared.status = "PIN removed. Set a new one"
                return true
            default:
                return false
            }
        }
    }

    // nil when the PIN is right, or what to tell the person
    static func check(_ code: String, _ place: String) -> String? {
        if left(place) > 0 { return waitText(left(place)) }
        var misses = store.dictionary(forKey: "misses") as? [String: Int] ?? [:]
        defer { store.set(misses, forKey: "misses") }
        if hash(code) == store.data(forKey: "codeHash") {
            misses[place] = nil
            return nil
        }
        NSSound.beep()
        Monitor.shared.caught("Wrong PIN to \(purpose)", always: true)
        let count = (misses[place] ?? 0) + 1
        misses[place] = count % 5
        guard count >= 5 else { return "That PIN is wrong. Try again." }
        var waits = store.dictionary(forKey: "waits") as? [String: Double] ?? [:]
        waits[place] = Date().timeIntervalSince1970 + 30
        store.set(waits, forKey: "waits")
        return waitText(30)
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
                               submits: Bool = false, place: String? = nil) -> (NSApplication.ModalResponse, String) {
        let alert = NSAlert()
        alert.messageText = title
        alert.informativeText = text
        buttons.forEach { alert.addButton(withTitle: $0) }
        let box = PeekField(width: 170, height: 30, size: 20, digits: true, submits: submits)
        alert.accessoryView = box
        alert.layout()
        alert.window.initialFirstResponder = box.field
        NSApp.activate(ignoringOtherApps: true)
        // After 5 wrong PINs the box is off and counts down
        var clock: Timer?
        if let place, left(place) > 0 {
            box.allow(false)
            alert.buttons[0].isEnabled = false
            alert.informativeText = waitText(left(place))
            let timer = Timer(timeInterval: 0.5, repeats: true) { timer in
                MainActor.assumeIsolated {
                    let seconds = CodeLock.left(place)
                    alert.informativeText = seconds > 0 ? CodeLock.waitText(seconds) : "You can try again now."
                    guard seconds == 0 else { return }
                    timer.invalidate()
                    alert.buttons[0].isEnabled = true
                    box.allow(true)
                    alert.window.makeFirstResponder(box.field)
                }
            }
            RunLoop.main.add(timer, forMode: .common)
            clock = timer
        }
        let answer = alert.runModal()
        clock?.invalidate()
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

    func allow(_ on: Bool) {
        secret.isEnabled = on
        plain.isEnabled = on
        eye.isEnabled = on
    }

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
    @Published private(set) var tries = 0  // wrong PINs, so the countdown knows when to start
    private(set) var target: NSRunningApplication?
    private var allowed: [String: pid_t] = [:]  // unlocked for now, until this copy of the app quits
    private var leftAt: [String: Date] = [:]    // when an unlocked app went to the background
    private var hiders: [String: Timer] = [:]   // hides it after five minutes there
    private var watcher: Timer?                 // runs only while a locked app is in front
    private var hadWindow: Set<pid_t> = []
    private var emptyLooks = 0
    private var awayLooks = 0
    private var elsewhere: Set<String> = []  // unlocked apps whose windows may be on another desktop
    private var panels: [NSPanel] = []
    private var attempt = 0
    @Published private(set) var faceWait = 0   // seconds until the next face check
    private var faceUntil: [String: Date] = [:]
    @Published private var gestureWrong: Set<String> = []  // apps where only the gesture was wrong last time
    var againText: String {
        let what = gestureWrong.contains(target?.bundleIdentifier ?? "") ? "Try Gesture Again" : "Try Face Again"
        return faceWait > 0 ? "\(what) in \(faceWait)" : what
    }
    private var faceClock: Timer?
    private var faceTries = 0
    private static let patience = 300.0

    func start() {
        let center = NSWorkspace.shared.notificationCenter
        func on(_ name: Notification.Name, _ act: @escaping @MainActor (NSRunningApplication) -> Void) {
            center.addObserver(forName: name, object: nil, queue: .main) { note in
                guard let app = note.userInfo?[NSWorkspace.applicationUserInfoKey] as? NSRunningApplication else { return }
                MainActor.assumeIsolated { act(app) }
            }
        }
        on(NSWorkspace.didActivateApplicationNotification) { [weak self] in self?.opened($0) }
        on(NSWorkspace.didDeactivateApplicationNotification) { [weak self] in self?.left($0) }
        on(NSWorkspace.didTerminateApplicationNotification) { [weak self] app in
            guard let self else { return }
            self.trace("ended", app)
            self.forgetClosed()
            if let target = self.target, target.isTerminated || target.processIdentifier == app.processIdentifier {
                self.close()
            }
        }
        on(NSWorkspace.didLaunchApplicationNotification) { [weak self] app in
            guard let self, let id = app.bundleIdentifier, self.apps.contains(id) else { return }
            self.trace("launched", app)
            if self.allowed[id] != app.processIdentifier { self.relock(id) }
            if app.isActive { self.opened(app) }
        }
        on(NSWorkspace.didHideApplicationNotification) { [weak self] app in
            guard let self, let id = app.bundleIdentifier, self.apps.contains(id) else { return }
            self.trace("hidden", app)
            if self.allowed[id] != nil { self.relock(id) }
        }
        on(NSWorkspace.didUnhideApplicationNotification) { [weak self] in if $0.isActive { self?.opened($0) } }
        center.addObserver(forName: NSWorkspace.activeSpaceDidChangeNotification, object: nil, queue: .main) { [weak self] _ in
            MainActor.assumeIsolated { self?.noteDesktopChange() }
        }
        checkFront()
    }

    private func noteDesktopChange() {
        let front = NSWorkspace.shared.frontmostApplication?.bundleIdentifier
        for id in allowed.keys where id != front { elsewhere.insert(id) }
    }

    // Only in test builds: shows in Xcode what a locked app is doing
    private func trace(_ what: String, _ app: NSRunningApplication) {
        #if DEBUG
        guard let id = app.bundleIdentifier, apps.contains(id) else { return }
        let pid = app.processIdentifier
        print("APPLOCK", what, id, "pid", pid, "allowed", allowed[id] ?? 0, "active", app.isActive, "hidden", app.isHidden,
              "ended", app.isTerminated, "onscreen", Self.hasWindow(pid, onScreen: true), "any", Self.hasWindow(pid, onScreen: false))
        #endif
    }

    static func name(_ id: String) -> String {
        guard let url = NSWorkspace.shared.urlForApplication(withBundleIdentifier: id) else { return id }
        return FileManager.default.displayName(atPath: url.path).replacingOccurrences(of: ".app", with: "")
    }

    static func icon(_ id: String) -> NSImage {
        let url = NSWorkspace.shared.urlForApplication(withBundleIdentifier: id)
        return url.map { NSWorkspace.shared.icon(forFile: $0.path) } ?? NSImage()
    }

    // The PIN is the way in when the camera fails
    func ready() -> Bool {
        if !CodeLock.isSet { CodeLock.choose() }
        if !CodeLock.isSet { Monitor.shared.status = "App Lock needs a PIN first" }
        return CodeLock.isSet
    }

    func lockApp(_ id: String) {
        guard ready(), !apps.contains(id) else { return }
        apps.append(id)
        UserDefaults.standard.set(apps, forKey: "lockedApps")
        Monitor.shared.status = "\(Self.name(id)) is locked"
    }

    func removeApp(_ id: String) {
        guard CodeLock.ask("To unlock \(Self.name(id)) for good") else { return }
        apps.removeAll { $0 == id }
        relock(id)
        UserDefaults.standard.set(apps, forKey: "lockedApps")
    }

    func forget() {
        apps.forEach(relock)
        apps = []
        UserDefaults.standard.removeObject(forKey: "lockedApps")
    }

    // Someone else may be at the Mac, so close everything that was open
    func lockAgain() {
        let open = allowed.values.compactMap { NSRunningApplication(processIdentifier: $0) }
        allowed.keys.forEach(relock)
        checkFront()
        open.forEach { $0.hide() }
    }

    // After the lock screen, the app that was in front is still there, but macOS does not say so
    func resume() {
        for delay in [0.3, 1.5] {
            DispatchQueue.main.asyncAfter(deadline: .now() + delay) { [weak self] in self?.checkFront() }
        }
    }

    private func checkFront() {
        if let front = NSWorkspace.shared.frontmostApplication { opened(front) }
    }

    // Ask again the next time this app comes to the front
    private func relock(_ id: String) {
        allowed[id] = nil
        leftAt[id] = nil
        elsewhere.remove(id)
        hiders.removeValue(forKey: id)?.invalidate()
    }

    // An app that was quit is locked again, however it was quit
    private func forgetClosed() {
        for (id, pid) in allowed where NSRunningApplication(processIdentifier: pid)?.isTerminated ?? true {
            relock(id)
            hadWindow.remove(pid)
        }
    }

    private func left(_ app: NSRunningApplication) {
        // The watcher stops by itself. Stopping it here could end the one that just started for the next app.
        guard let id = app.bundleIdentifier, allowed[id] == app.processIdentifier else { return }
        leftAt[id] = Date()
        hiders[id]?.invalidate()
        let timer = Timer(timeInterval: Self.patience, repeats: false) { [weak self] _ in
            MainActor.assumeIsolated {
                self?.relock(id)
                app.hide()
            }
        }
        timer.tolerance = 5
        RunLoop.main.add(timer, forMode: .common)
        hiders[id] = timer
        trace("left", app)
        // Some apps, such as WhatsApp, keep running after you quit them. Then no window is left on the screen.
        for delay in [0.2, 0.5, 1.2] {
            DispatchQueue.main.asyncAfter(deadline: .now() + delay) { [weak self] in
                guard let self, self.allowed[id] == app.processIdentifier, !app.isActive else { return }
                self.trace("away", app)
                if self.wasClosed(app, id) { self.relock(id) }
            }
        }
    }

    // true when an unlocked app was quit, hidden or has lost its last window
    private func wasClosed(_ app: NSRunningApplication, _ id: String) -> Bool {
        if app.isTerminated || app.isHidden { return true }
        return !elsewhere.contains(id) && !Self.hasWindow(app.processIdentifier, onScreen: true)
            && !Self.hasMinimized(app.processIdentifier)
    }

    // macOS does not say when an app's last window is closed, so look often while it is in front
    private func startWatching() {
        guard watcher == nil else { return }
        emptyLooks = 0
        awayLooks = 0
        let timer = Timer(timeInterval: 0.15, repeats: true) { [weak self] _ in
            MainActor.assumeIsolated { self?.watch() }
        }
        timer.tolerance = 0.05
        RunLoop.main.add(timer, forMode: .common)
        watcher = timer
    }

    private func stopWatching() {
        watcher?.invalidate()
        watcher = nil
    }

    private func watch() {
        guard let app = NSWorkspace.shared.frontmostApplication, let id = app.bundleIdentifier, apps.contains(id),
              !screenIsLocked else {
            awayLooks += 1  // macOS can be a moment late in saying which app is in front
            if awayLooks >= 7 { stopWatching() }
            return
        }
        awayLooks = 0
        let pid = app.processIdentifier
        if Self.hasWindow(pid, onScreen: true) {
            hadWindow.insert(pid)
            emptyLooks = 0
            if allowed[id] != pid, target == nil { opened(app) }
            return
        }
        guard allowed[id] == pid, hadWindow.contains(pid) else { return }
        emptyLooks += 1
        if emptyLooks == 1 { trace("no window", app) }
        guard emptyLooks >= 2, !Self.hasMinimized(pid) else { return }
        relock(id)
        hadWindow.remove(pid)
        app.hide()
    }

    private static func hasWindow(_ pid: pid_t, onScreen: Bool) -> Bool {
        let which: CGWindowListOption = onScreen ? [.optionOnScreenOnly, .excludeDesktopElements] : [.excludeDesktopElements]
        let list = CGWindowListCopyWindowInfo(which, kCGNullWindowID) as? [[String: Any]] ?? []
        return list.contains { window in
            guard let owner = window[kCGWindowOwnerPID as String] as? Int, owner == Int(pid),
                  window[kCGWindowLayer as String] as? Int == 0,
                  (window[kCGWindowAlpha as String] as? Double ?? 1) > 0.01,  // some apps keep an invisible window
                  let box = window[kCGWindowBounds as String] as? [String: Double] else { return false }
            return (box["Width"] ?? 0) > 80 && (box["Height"] ?? 0) > 80
        }
    }

    // A window in the Dock is still open
    private static func hasMinimized(_ pid: pid_t) -> Bool {
        guard AXIsProcessTrusted() else { return false }
        let app = AXUIElementCreateApplication(pid)
        AXUIElementSetMessagingTimeout(app, 0.5)
        var value: CFTypeRef?
        guard AXUIElementCopyAttributeValue(app, kAXWindowsAttribute as CFString, &value) == .success else { return false }
        return ((value as? [AXUIElement]) ?? []).contains { window in
            var small: CFTypeRef?
            AXUIElementCopyAttributeValue(window, kAXMinimizedAttribute as CFString, &small)
            return small as? Bool == true
        }
    }

    private func opened(_ app: NSRunningApplication) {
        guard Monitor.shared.enabled, !screenIsLocked, let id = app.bundleIdentifier, apps.contains(id) else { return }
        trace("opened", app)
        startWatching()
        if allowed[id] == app.processIdentifier {
            hiders.removeValue(forKey: id)?.invalidate()
            let closed = leftAt[id].map { Date().timeIntervalSince($0) > Self.patience || wasClosed(app, id) } ?? false
            guard closed else {
                leftAt[id] = nil
                elsewhere.remove(id)
                return
            }
        }
        relock(id)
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
        // A PIN question that is still open would end up behind the cover and freeze everything
        if NSApp.modalWindow != nil { NSApp.abortModal() }
        let main = NSScreen.main ?? NSScreen.screens.first
        for screen in NSScreen.screens.sorted(by: { a, b in a == main && b != main }) {
            let panel = CoverPanel(contentRect: screen.frame, styleMask: [.borderless], backing: .buffered, defer: false)
            panel.isReleasedWhenClosed = false
            panel.hidesOnDeactivate = false
            panel.worksWhenModal = true  // a question behind it must never freeze it
            panel.level = NSWindow.Level(rawValue: NSWindow.Level.statusBar.rawValue + 1)
            panel.collectionBehavior = [.canJoinAllSpaces, .fullScreenAuxiliary, .stationary]
            panel.backgroundColor = .black
            panel.contentView = panels.isEmpty ? NSHostingView(rootView: CoverView(guardian: self)) : NSView()
            panel.setFrame(screen.frame, display: true)
            panel.orderFrontRegardless()
            panels.append(panel)
        }
    }

    // After a face that did not match, the next check starts by itself: in 30 seconds, or 10 if only the gesture was wrong
    private func waitForFace(_ id: String) {
        func left() -> Int { min(30, max(0, Int((faceUntil[id]?.timeIntervalSinceNow ?? 0).rounded(.up)))) }
        faceClock?.invalidate()
        faceWait = left()
        let timer = Timer(timeInterval: 0.5, repeats: true) { [weak self] timer in
            MainActor.assumeIsolated {
                guard let self else { return timer.invalidate() }
                self.faceWait = left()
                guard self.faceWait == 0 else { return }
                timer.invalidate()
                // Nobody may be there anymore, so stop after 10 checks. The button still works.
                if self.target != nil, self.faceTries < 10, !screenIsLocked { self.lookForOwner() }
            }
        }
        RunLoop.main.add(timer, forMode: .common)
        faceClock = timer
    }

    func lookForOwner() {
        let id = target?.bundleIdentifier ?? ""
        if let until = faceUntil[id], until > Date() { return waitForFace(id) }
        attempt += 1
        let current = attempt
        note = ""
        looking = Monitor.shared.checkOwner { [weak self] yes in
            guard let self, self.attempt == current, self.target != nil else { return }
            self.looking = false
            if yes { return self.letIn(Monitor.shared.handsWanted == 0 ? "face" : "face and gesture") }
            // Your face with the wrong gesture: a short wait and no photo
            let gestureOnly = Monitor.shared.handsWanted > 0 && Monitor.shared.sawOwner
            if gestureOnly { self.gestureWrong.insert(id) } else { self.gestureWrong.remove(id) }
            self.faceTries += 1
            self.faceUntil[id] = Date().addingTimeInterval(gestureOnly ? 10 : 30)
            self.waitForFace(id)
            if gestureOnly {
                self.note = "The gesture was wrong. Try it again, or use your PIN."
            } else {
                self.note = Monitor.shared.handsWanted == 0 ? "The face did not match. Wait, or use your PIN."
                    : "The face and gesture did not match. Wait, or use your PIN."
                Monitor.shared.caught("Tried to open \(Self.name(id))", always: false, ownerToo: true)
            }
        }
        if !looking { note = "Face Unlock is not ready. Use your PIN." }
    }

    func tryCode(_ code: String) {
        guard CodeLock.isSet else {
            note = "No PIN is set. Click Cancel, then set one in ConvenLock."
            return
        }
        let id = target?.bundleIdentifier ?? ""
        CodeLock.purpose = "open \(Self.name(id))"
        guard let problem = CodeLock.check(code, id) else { return letIn("PIN") }
        note = CodeLock.left(id) > 0 ? "" : problem  // the countdown says it
        tries += 1
        if looking {  // free the camera, so it can take the photo now
            attempt += 1
            looking = false
            Monitor.shared.stopChecking()
        }
    }

    private func letIn(_ how: String) {
        guard let app = target, let id = app.bundleIdentifier else { return close() }
        allowed[id] = app.processIdentifier
        leftAt[id] = nil
        faceUntil[id] = nil
        gestureWrong.remove(id)
        close()
        app.unhide()
        NSApp.yieldActivation(to: app)
        app.activate(from: .current, options: [.activateAllWindows])
        Monitor.shared.log(true, "\(Self.name(id)) opened with \(how)", "App Lock")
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
        faceClock?.invalidate()
        faceClock = nil
        faceWait = 0
        faceTries = 0
        target = nil
        note = ""
        panels.forEach { $0.orderOut(nil) }
        panels = []
    }
}

// The apps on this Mac, for the list where you choose what to lock
nonisolated struct InstalledApp: Identifiable, Sendable {
    let id: String
    let name: String
    let path: String
    let web: Bool  // a website saved as an app by Safari, Chrome or another browser

    static func all(except own: String) -> [InstalledApp] {
        let files = FileManager.default
        let home = files.homeDirectoryForCurrentUser.appendingPathComponent("Applications").path
        var found: [String: InstalledApp] = [:]
        func look(_ folder: String, _ depth: Int) {
            for item in (try? files.contentsOfDirectory(atPath: folder)) ?? [] where !item.hasPrefix(".") {
                let path = folder + "/" + item
                if item.hasSuffix(".app") {
                    guard let id = Bundle(path: path)?.bundleIdentifier, id != own, id != "com.apple.finder",
                          found[id] == nil else { continue }
                    let name = files.displayName(atPath: path).replacingOccurrences(of: ".app", with: "")
                    let web = path.hasPrefix(home) && (id.contains(".app.") || id.contains("WebApp"))
                    found[id] = InstalledApp(id: id, name: name, path: path, web: web)
                } else if depth > 0 {
                    var folderHere: ObjCBool = false
                    if files.fileExists(atPath: path, isDirectory: &folderHere), folderHere.boolValue { look(path, depth - 1) }
                }
            }
        }
        for root in ["/Applications", home, "/System/Applications", "/System/Cryptexes/App/System/Applications"] { look(root, 2) }
        return found.values.sorted { $0.name.localizedStandardCompare($1.name) == .orderedAscending }
    }
}

// Photos of people who tried to get in. They stay in ConvenLock's own folder on this Mac.
struct Intruder: Codable, Identifiable {
    // Such as "14th Jan, 2026, 9:40 PM"
    var when: String {
        let day = Calendar(identifier: .gregorian).component(.day, from: date)
        let ending = (11...13).contains(day) ? "th" : [1: "st", 2: "nd", 3: "rd"][day % 10] ?? "th"
        let month = DateFormatter()
        month.calendar = Calendar(identifier: .gregorian)
        month.locale = Locale(identifier: "en_US_POSIX")
        month.dateFormat = "MMM, yyyy"
        return "\(day)\(ending) \(month.string(from: date)), \(date.formatted(date: .omitted, time: .shortened))"
    }
    var id = UUID()
    var date = Date()
    let what: String
    var kept = false
    var ends: Date { date.addingTimeInterval(12 * 3600) }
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
        let width = min(1080, max(image.width, 1)), height = width * image.height / max(image.width, 1)
        guard let canvas = CGContext(data: nil, width: width, height: height, bitsPerComponent: 8, bytesPerRow: 0,
                                     space: CGColorSpaceCreateDeviceRGB(),
                                     bitmapInfo: CGImageAlphaInfo.noneSkipLast.rawValue) else { return false }
        canvas.draw(image, in: CGRect(x: 0, y: 0, width: width, height: height))
        let item = Intruder(what: what)
        Self.write(what, item.when, on: canvas, width: CGFloat(width))
        let files = FileManager.default
        try? files.createDirectory(at: folder, withIntermediateDirectories: true, attributes: [.posixPermissions: 0o700])
        guard let small = canvas.makeImage(),
              let data = NSBitmapImageRep(cgImage: small).representation(using: .jpeg, properties: [.compressionFactor: 0.7]),
              files.createFile(atPath: file(item.id).path, contents: data, attributes: [.posixPermissions: 0o600])
        else { return false }
        list.insert(item, at: 0)
        // Never more than 100 that nobody saved
        for old in list.filter({ !$0.kept }).dropFirst(100) { delete(old.id) }
        clean()
        return true
    }

    // A small white label in the bottom left corner: what happened, and when under it
    private static func write(_ what: String, _ when: String, on canvas: CGContext, width: CGFloat) {
        let unit = width / 640
        let words = NSMutableAttributedString(string: what + "\n", attributes: [
            .font: NSFont.systemFont(ofSize: 15 * unit, weight: .semibold), .foregroundColor: NSColor.black])
        words.append(NSAttributedString(string: when, attributes: [
            .font: NSFont.monospacedDigitSystemFont(ofSize: 13 * unit, weight: .regular),
            .foregroundColor: NSColor.black]))
        let style = NSMutableParagraphStyle()
        style.lineSpacing = 2 * unit
        words.addAttribute(.paragraphStyle, value: style, range: NSRange(location: 0, length: words.length))
        let size = words.boundingRect(with: NSSize(width: width - 56 * unit, height: 400 * unit),
                                      options: [.usesLineFragmentOrigin]).size
        let label = NSRect(x: 14 * unit, y: 14 * unit, width: ceil(size.width) + 24 * unit, height: ceil(size.height) + 16 * unit)
        NSGraphicsContext.saveGraphicsState()
        NSGraphicsContext.current = NSGraphicsContext(cgContext: canvas, flipped: false)
        NSColor.white.withAlphaComponent(0.9).setFill()
        NSBezierPath(roundedRect: label, xRadius: 9 * unit, yRadius: 9 * unit).fill()
        words.draw(with: label.insetBy(dx: 12 * unit, dy: 8 * unit), options: [.usesLineFragmentOrigin])
        NSGraphicsContext.restoreGraphicsState()
    }

    func keep(_ id: UUID) {
        guard let i = list.firstIndex(where: { $0.id == id }) else { return }
        list[i].kept = true
        clean()
    }

    // Saves a copy anywhere the person chooses, starting in Downloads
    func download(_ item: Intruder) {
        let panel = NSSavePanel()
        panel.directoryURL = .downloadsDirectory
        panel.allowedContentTypes = [.jpeg]
        panel.nameFieldStringValue = "ConvenLock \(item.when).jpg".replacingOccurrences(of: ":", with: ".")
        let photo = file(item.id)
        panel.begin { answer in
            guard answer == .OK, let place = panel.url else { return }
            do {
                try Data(contentsOf: photo).write(to: place, options: .atomic)
                NSWorkspace.shared.activateFileViewerSelecting([place])
            } catch {
                NSAlert(error: error).runModal()
            }
        }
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

    // Deletes photos older than 12 hours, then waits for the next one to get that old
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

// One photo, with what happened and when
// A list that scrolls by itself, so the rest of the pop-up stays still
struct ScrollList<Content: View>: View {
    let t: Theme
    let limit: CGFloat
    let content: Content
    @State private var height: CGFloat

    init(t: Theme, limit: CGFloat, @ViewBuilder content: () -> Content) {
        self.t = t
        self.limit = limit
        self.content = content()
        _height = State(initialValue: limit)
    }

    var body: some View {
        ScrollView {
            LazyVStack(spacing: 0) { content }
                .onGeometryChange(for: CGFloat.self) { $0.size.height } action: { height = $0 }
        }
        .scrollBounceBehavior(.basedOnSize)
        .frame(height: min(height, limit))
        .background(t.inset)
        .clipShape(RoundedRectangle(cornerRadius: 10))
    }
}

struct IntruderRow: View {
    let item: Intruder
    let t: Theme
    @State private var large = false
    @State private var choosing = false

    // Closes the small window first, so the save window is not behind it
    private func download() {
        choosing = false
        DispatchQueue.main.asyncAfter(deadline: .now() + 0.2) { Intruders.shared.download(item) }
    }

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
                Text(item.what).font(.system(size: 13.5, weight: .medium)).fixedSize(horizontal: false, vertical: true)
                Text(item.when).font(.system(size: 12)).foregroundStyle(t.soft)
                Text(item.kept ? "Saved" : "Deletes \(item.ends.formatted(.relative(presentation: .named)))")
                    .font(.system(size: 12)).foregroundStyle(item.kept ? t.good : t.soft)
            }
            Spacer(minLength: 8)
            VStack(spacing: 6) {
                if item.kept {
                    Button("Download…") { download() }.buttonStyle(AppButton(t: t, height: 26))
                } else {
                    Button("Save…") { choosing = true }.buttonStyle(AppButton(t: t, strong: true, height: 26))
                        .popover(isPresented: $choosing) {
                            VStack(alignment: .leading, spacing: 8) {
                                Button("Keep in ConvenLock") {
                                    choosing = false
                                    Intruders.shared.keep(item.id)
                                }
                                Text("It stays here until you delete it.").font(.system(size: 12)).foregroundStyle(t.soft)
                                Button("Download…") { download() }.padding(.top, 4)
                                Text("Makes a file that you can send to people.").font(.system(size: 12)).foregroundStyle(t.soft)
                            }
                            .buttonStyle(AppButton(t: t, height: 30, wide: true))
                            .padding(14).frame(width: 270).background(t.popup)
                        }
                }
                Button("Delete") { Intruders.shared.delete(item.id) }.buttonStyle(AppButton(t: t, height: 26))
            }
        }
        .padding(.horizontal, 12).padding(.vertical, 9)
    }
}

final class CoverPanel: NSPanel {
    // Command + Q and Command + W close the lock window, like Cancel
    override func performKeyEquivalent(with event: NSEvent) -> Bool {
        if event.modifierFlags.intersection([.command, .option, .control, .shift]) == .command,
           ["q", "w"].contains(event.charactersIgnoringModifiers?.lowercased() ?? "") {
            if !event.isARepeat { AppGuard.shared.cancel() }
            return true
        }
        return super.performKeyEquivalent(with: event)
    }

    override var canBecomeKey: Bool { true }
    override var canBecomeMain: Bool { true }
}

struct CoverView: View {
    @ObservedObject var guardian: AppGuard
    @ObservedObject private var paint = Paint.shared
    @State private var code = ""
    @State private var seen = false
    @State private var left = 0  // seconds to wait after 5 wrong PINs
    @FocusState private var typing: Bool

    var body: some View {
        let t = paint.theme(.dark)
        let id = guardian.target?.bundleIdentifier ?? ""
        VStack(spacing: 16) {
            Image(nsImage: AppGuard.icon(id)).resizable().frame(width: 96, height: 96)
            Text("\(AppGuard.name(id)) is locked").font(.system(size: 26, weight: .semibold))
            if guardian.looking {
                Label(Monitor.shared.handsWanted == 0 ? "Look at the camera" : "Look at the camera and hold your gesture",
                      systemImage: "faceid").font(.title3).foregroundStyle(t.soft)
            } else {
                Button(guardian.againText) { guardian.lookForOwner() }
                    .buttonStyle(AppButton(t: t, height: 34)).monospacedDigit().disabled(guardian.faceWait > 0)
            }
            Group {
                if seen { TextField("6-digit PIN", text: $code) } else { SecureField("6-digit PIN", text: $code) }
            }
                .textFieldStyle(.roundedBorder).multilineTextAlignment(.center)
                .font(.title2).frame(width: 180).focused($typing).disabled(left > 0)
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
            Text(left > 0 ? CodeLock.waitText(left) : guardian.note).monospacedDigit().foregroundStyle(t.warn).frame(minHeight: 20)
            Text("Forgot your PIN? Open ConvenLock and click Forgot PIN there.").font(.system(size: 12.5)).foregroundStyle(t.soft)
            Button("Cancel") { guardian.cancel() }.buttonStyle(AppButton(t: t, height: 34)).keyboardShortcut(.cancelAction)
        }
        .foregroundStyle(.white)
        .frame(maxWidth: .infinity, maxHeight: .infinity)
        .overlay(alignment: .topLeading) {
            Button { guardian.cancel() } label: {
                Image(systemName: "xmark.circle.fill").font(.system(size: 26)).foregroundStyle(t.soft)
                    .frame(width: 44, height: 44).contentShape(Rectangle())
            }
            .buttonStyle(.plain).padding(.leading, 20).padding(.top, 44)  // below the camera notch
            .help("Close (Command + Q)").accessibilityLabel("Close")
        }
        .background(t.base)
        .environment(\.colorScheme, .dark)
        .onAppear { typing = true }
        .task(id: guardian.tries) {
            left = CodeLock.left(id)
            guard left > 0 else { return }
            while left > 0 {
                try? await Task.sleep(for: .milliseconds(500))
                if Task.isCancelled { return }
                left = CodeLock.left(id)
            }
            typing = true
        }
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
    private var historyTimer: Timer?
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
                AppGuard.shared.resume()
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
        cleanActivity()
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
        updateVoice()
        status = "Listening. Say your phrase"
    }

    private func endSummon() {
        guard summoned else { return updateVoice() }
        summoned = false
        updateVoice()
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
                                 detail: "Turn on ConvenLock in the list that opens",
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
        askThen { $0.keepVoice(true); $0.status = "Voice Lock is on" }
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

    // Deletes what is older than 12 hours, then waits for the next one to get that old
    private func cleanActivity() {
        var fresh = 0
        let now = Date()
        let left = activity.filter { item in
            if item.saved { return true }
            fresh += 1
            return item.ends > now && fresh <= 100
        }
        if left.count != activity.count { activity = left }
        UserDefaults.standard.set(try? JSONEncoder().encode(activity), forKey: "activity")
        historyTimer?.invalidate()
        historyTimer = nil
        guard let next = activity.filter({ !$0.saved }).map(\.ends).min() else { return }
        let timer = Timer(fire: next.addingTimeInterval(1), interval: 0, repeats: false) { [weak self] _ in
            MainActor.assumeIsolated { self?.cleanActivity() }
        }
        timer.tolerance = 60
        RunLoop.main.add(timer, forMode: .common)
        historyTimer = timer
    }

    func keep(_ id: UUID) {
        guard let i = activity.firstIndex(where: { $0.id == id }) else { return }
        activity[i].kept = true
        cleanActivity()
    }

    func deleteActivity(_ id: UUID) {
        activity.removeAll { $0.id == id }
        cleanActivity()
    }

    func log(_ good: Bool, _ title: String, _ detail: String) {
        activity.insert(Activity(good: good, title: title, detail: detail), at: 0)
        cleanActivity()
        status = title
    }

    // Keeps what was saved
    func clearActivity() {
        activity.removeAll { !$0.saved }
        cleanActivity()
    }

    private func percent(_ value: Double) -> String { "\(Int((max(value, 0) * 100).rounded()))%" }

    private func logUnlock() {
        guard enabled else { return }
        guard auto else { return log(true, "Unlocked with password or Touch ID", "Face Unlock is off") }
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
            if gesture >= 1 { return "Face matched, but your fingers or thumb were not held as you saved them" }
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
        activity = []
        cleanActivity()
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
    var sawOwner: Bool { (seenSoFar.face ?? 0) >= faceLimit }  // in the last face check

    private var snapping = false      // the camera is on only to photograph someone
    private var waiting: String?      // a photo to take when the face check ends
    private var snapTitle: String?    // the wrong PIN that is being photographed
    private var queued: [String] = []  // wrong PINs typed while the camera was busy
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
        snapTitle = nil
        cameraOn = false
        camera.stop()
        if !queued.isEmpty { DispatchQueue.main.async { [weak self] in self?.nextPhoto() } }
    }

    private func nextPhoto() {
        guard !cameraOn, !queued.isEmpty else { return }
        caught(queued.removeFirst(), always: true)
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
        status = on ? "Ready" : "Face Unlock is off"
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
        // Voice Lock has already written its own line
        if let last = activity.first, last.title.hasPrefix("Locked by"), Date().timeIntervalSince(last.date) < 6 {} else {
            log(true, "Mac locked", "By you, or because it was not used")
        }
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
        if snapping, let snapTitle { queued.insert(snapTitle, at: 0) }  // take it after the face check
        snapTitle = nil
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

    // Takes one photo of someone who tried to get in.
    // always: a wrong PIN. Each one is photographed, whoever typed it.
    // ownerToo: a failed check on a locked app, since someone may hold up a picture of the owner.
    // Otherwise, on the lock screen, the owner's face is not kept.
    func caught(_ what: String, always: Bool, ownerToo: Bool = false) {
        guard Intruders.shared.on, AVCaptureDevice.authorizationStatus(for: .video) == .authorized else {
            queued = []
            return waiting = nil
        }
        let everyone = always || waiting != nil
        guard everyone || Date().timeIntervalSince(lastCaught) > 30 else { return }
        if cameraOn {
            if !snapping { waiting = what }  // the face check is using the camera, so take it right after
            else if always, queued.count < 5 { queued.append(what) }
            return
        }
        let title = waiting ?? what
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
            if everyone || ownerToo || !owner { self.keepPhoto(shot.image, title) }
        }
        snapping = true
        snapTitle = everyone ? title : nil
        let current = run
        DispatchQueue.main.asyncAfter(deadline: .now() + 4) { [weak self] in
            guard let self, self.run == current else { return }
            self.stopCamera()
            if everyone { self.keepPhoto(shot.image, title) }
        }
    }

    private func keepPhoto(_ image: CGImage?, _ what: String) {
        guard let image, Intruders.shared.add(image, what) else { return }
        lastCaught = Date()
        status = what  // the photo is in History by itself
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
        let shown = min(best, 1)  // 1: the fingers were different
        seenSoFar.gesture = min(seenSoFar.gesture ?? shown, shown)
        return best < 0.25
    }

    // The average alone is not enough: a fist can come close to an open hand. So every finger that is
    // straight in the saved gesture must be straight now, and every folded one folded.
    private func sameFingers(_ saved: [Double], _ now: [Double]) -> Bool {
        func gap(_ pose: [Double], _ i: Int, _ j: Int) -> Double? {
            guard pose.count >= 42 else { return nil }
            let size = hypot(pose[i * 2] - pose[j * 2], pose[i * 2 + 1] - pose[j * 2 + 1])
            return size.isFinite ? size : nil
        }
        // How far the fingertip is from the wrist, compared to its knuckle: about 1.8 straight, 1 folded
        func reach(_ pose: [Double], _ knuckle: Int) -> Double? {
            guard let tip = gap(pose, knuckle + 3, 0), let base = gap(pose, knuckle, 0), base > 0 else { return nil }
            return tip / base
        }
        for knuckle in [5, 9, 13, 17] {
            let old = reach(saved, knuckle), new = reach(now, knuckle)
            if let old, let new {
                if abs(old - new) > 0.4 { return false }
            } else if old != nil || (new ?? 0) > 1.4 {
                return false  // hidden now, or hidden when saved but straight now
            }
        }
        // The thumb: how far its tip is from the little finger's knuckle, compared to the palm
        func thumb(_ pose: [Double]) -> Double? {
            guard let out = gap(pose, 4, 17), let palm = gap(pose, 9, 0), palm > 0 else { return nil }
            return out / palm
        }
        if let old = thumb(saved), let new = thumb(now), abs(old - new) > 0.5 { return false }
        return true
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
        guard joints.count >= 14, sizeA > 0, sizeB > 0, sameFingers(a, b) else { return .infinity }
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
    @ObservedObject private var paint = Paint.shared
    @Environment(\.colorScheme) private var scheme
    private var t: Theme { paint.theme(scheme) }

    private var finished: Bool { m.lesson == nil }
    private var count: Int { m.lesson?.count ?? Monitor.lessons }

    var body: some View {
        VStack(spacing: 18) {
            ZStack {
                Circle().fill((finished ? t.good : t.tint).opacity(0.18))
                    .frame(width: 96, height: 96)
                    .scaleEffect(finished ? 1 : 1 + CGFloat(m.level) * 0.35)
                    .animation(.easeOut(duration: 0.12), value: m.level)
                Image(systemName: finished ? "checkmark" : "mic.fill")
                    .font(.system(size: 34, weight: .semibold))
                    .foregroundStyle(finished ? t.good : t.tint)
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
                        .foregroundStyle(i < count ? t.good : t.soft)
                }
            }
            .accessibilityElement()
            .accessibilityLabel("\(count) of \(Monitor.lessons) recorded")
            if !finished {
                Text(m.lessonNote).foregroundStyle(t.soft).multilineTextAlignment(.center)
                    .frame(minHeight: 36)
                Text("Sit where you normally do, in a quiet room, and use your normal voice. To change the phrase, cancel first.")
                    .font(.caption).foregroundStyle(t.soft).multilineTextAlignment(.center)
            }
            if finished {
                Button("Done") { m.closeTeaching() }
                    .buttonStyle(AppButton(t: t, strong: true, height: 34)).keyboardShortcut(.defaultAction)
            } else {
                HStack {
                    Button("Cancel") { m.closeTeaching() }.keyboardShortcut(.cancelAction)
                    Button(m.recordingNow == .listening ? "Listening…"
                           : m.recordingNow == .checking ? "Checking…" : "Record") { m.recordPhrase() }
                        .buttonStyle(AppButton(t: t, strong: true, height: 34)).keyboardShortcut(.defaultAction)
                        .disabled(m.recordingNow != .ready)
                }
                .buttonStyle(AppButton(t: t, height: 34))
            }
        }
        .padding(24)
    }
}

// MARK: Hints

// Shown only while macOS asks for something, to say which button to click
nonisolated enum Hint: Sendable {
    case keychain, camera, microphone, speech, accessibility

    var title: String {
        switch self {
        case .keychain: return "macOS is asking about your saved password"
        case .camera: return "macOS is asking about the camera"
        case .microphone: return "macOS is asking about the microphone"
        case .speech: return "macOS is asking about speech recognition"
        case .accessibility: return "Let ConvenLock unlock your Mac"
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
    @ObservedObject private var paint = Paint.shared
    @Environment(\.colorScheme) private var scheme

    var body: some View {
        let t = paint.theme(scheme)
        let odd = Monitor.unusualWords(phrase)
        VStack(alignment: .leading, spacing: 4) {
            if !odd.isEmpty {
                Label("Your Mac may not recognize \u{201C}\(odd.joined(separator: ", "))\u{201D}. Try a common word instead.",
                      systemImage: "exclamationmark.triangle.fill")
                    .foregroundStyle(t.warn)
            }
            Text("Use two or more everyday English words, like \u{201C}please lock the mac\u{201D}. Avoid names and rare words like Jarvis or Omega. They are often heard wrong.")
                .foregroundStyle(t.soft)
        }
        .font(.system(size: 12.5))
        .fixedSize(horizontal: false, vertical: true)
    }
}

struct HintView: View {
    let hint: Hint
    @State private var shown = false
    @ObservedObject private var paint = Paint.shared
    @Environment(\.colorScheme) private var scheme

    var body: some View {
        let t = paint.theme(scheme)
        HStack(alignment: .top, spacing: 14) {
            Image(systemName: "hand.point.up.left.fill").font(.title2).foregroundStyle(t.onTint)
                .frame(width: 40, height: 40)
                .background(t.tint, in: Circle())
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
                .buttonStyle(.plain).foregroundStyle(t.soft)
                .accessibilityLabel("Close hint")
        }
        .padding(16)
        .background(t.popup, in: RoundedRectangle(cornerRadius: 14))
        .overlay(RoundedRectangle(cornerRadius: 14).stroke(t.tint, lineWidth: 1.5))
        .shadow(color: .black.opacity(0.45), radius: 14, y: 5)
        .onAppear { shown = true }
    }
}

// Shown the first time the app opens, and again from Options
struct GuideView: View {
    @ObservedObject var m: Monitor
    @ObservedObject private var paint = Paint.shared
    @Environment(\.colorScheme) private var scheme
    @State private var step = 0
    @State private var phrase = Monitor.shared.phrase
    private let last = 4
    private var t: Theme { paint.theme(scheme) }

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
                    Capsule().fill(i <= step ? t.tint : t.soft.opacity(0.35))
                        .frame(height: 4)
                }
            }
            .padding(.horizontal, 30)
            .padding(.top, 20)
            .accessibilityElement()
            .accessibilityLabel("Step \(step + 1) of \(last + 1)")

            ScrollView {
                VStack(spacing: 18) { page }
                    .padding(26)
                    .frame(maxWidth: .infinity)
                    .background(t.card, in: RoundedRectangle(cornerRadius: 14))
                    .overlay(RoundedRectangle(cornerRadius: 14).stroke(t.line, lineWidth: t.dark ? 1 : 0))
                    .shadow(color: t.shadow, radius: 7, y: 3)
                    .padding(20)
            }
            .scrollBounceBehavior(.basedOnSize)
            HStack {
                if step > 0 { Button("Back") { step -= 1 } }
                Spacer()
                if step == 0 { Button("Skip Guide") { m.finishGuide() } }
                Button(step == 0 ? "Start" : step == last ? "Finish" : done ? "Continue" : "Skip for Now") {
                    if step == last { m.finishGuide() } else { step += 1 }
                }
                .buttonStyle(AppButton(t: t, strong: true, height: 34))
                .keyboardShortcut(.defaultAction)
            }
            .buttonStyle(AppButton(t: t, height: 34))
            .padding(.horizontal, 20).padding(.bottom, 20)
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
            Button(m.hasFace ? "Change Face…" : "Set Up Face…") { m.openRecorder() }.buttonStyle(AppButton(t: t, strong: !m.hasFace, height: 34))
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
            .buttonStyle(AppButton(t: t, height: 34))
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
            .buttonStyle(AppButton(t: t, strong: m.voiceSamples.isEmpty, height: 34))
            asks([("Microphone", "Allow"), ("Speech recognition", "Allow")])
            state(!m.voiceSamples.isEmpty, "Your voice is saved")
        default:
            heading("checkmark.circle", "How to use it", "ConvenLock keeps working when you close its window.")
            VStack(alignment: .leading, spacing: 14) {
                point("mic", "To lock", m.howToLock)
                point("faceid", "To unlock", m.handsWanted == 0 ? "Press any key and look at the camera."
                      : "Look at the camera and hold the same gesture you saved.")
                point("menubar.rectangle", "Lock icon", "Find it at the top right of your screen to open, turn off or quit ConvenLock.")
                point("square.grid.2x2", "Lock apps too", "Open App Lock, choose apps and set a PIN. They open with your face or your PIN.")
                point("clock.arrow.circlepath", "If it doesn't unlock", "Use your password or Touch ID, then open History to see why.")
            }
            Toggle("Start ConvenLock every time I log in", isOn: Binding(
                get: { m.atLogin }, set: { m.setLogin($0) }))
                .toggleStyle(.switch)
            note("Keep this on. After a restart, type your Mac password once. After that, your face and voice work by themselves.")
        }
    }

    private func heading(_ icon: String, _ title: String, _ text: String) -> some View {
        VStack(spacing: 10) {
            Image(systemName: icon).font(.system(size: 44, weight: .light)).foregroundStyle(t.tint)
                .frame(height: 56)
            Text(title).font(.title.bold())
            Text(text).foregroundStyle(t.soft)
        }
        .multilineTextAlignment(.center)
    }

    private func point(_ icon: String, _ title: String, _ text: String) -> some View {
        HStack(alignment: .top, spacing: 12) {
            Image(systemName: icon).font(.title3).foregroundStyle(t.tint).frame(width: 28)
            VStack(alignment: .leading, spacing: 2) {
                Text(title).font(.headline)
                Text(text).foregroundStyle(t.soft).fixedSize(horizontal: false, vertical: true)
            }
            Spacer(minLength: 0)
        }
    }

    private func number(_ n: Int, _ text: String) -> some View {
        HStack(alignment: .firstTextBaseline, spacing: 10) {
            Text("\(n).").bold().foregroundStyle(t.tint).frame(width: 20, alignment: .trailing)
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
                    Text("Click").foregroundStyle(t.soft)
                    Text(item.button).bold().foregroundStyle(t.onTint)
                        .padding(.horizontal, 10).padding(.vertical, 4)
                        .background(t.tint, in: RoundedRectangle(cornerRadius: 7))
                }
            }
            Text("If you see Always Allow, choose it, so macOS does not ask again. Don't choose Don't Allow or Deny, or this step won't work.")
                .font(.caption).foregroundStyle(t.soft).fixedSize(horizontal: false, vertical: true)
        }
        .padding(14)
        .background(t.inset, in: RoundedRectangle(cornerRadius: 10))
    }

    @ViewBuilder private func state(_ yes: Bool, _ text: String) -> some View {
        if yes { Label(text, systemImage: "checkmark.circle.fill").foregroundStyle(t.good) }
    }

    private func note(_ text: String) -> some View {
        Text(text).font(.callout).foregroundStyle(t.soft).multilineTextAlignment(.center)
            .fixedSize(horizontal: false, vertical: true)
    }
}

// The three things to know about each feature, shown at the top of its pop-up
struct About {
    let icon: String
    let title: String
    let points: [(icon: String, title: String, text: String)]

    private init(_ icon: String, _ title: String, does: String, again: String? = nil, tries: String, limit: String) {
        self.icon = icon
        self.title = title
        points = [("checkmark.circle", "What it does", does)]
            + (again.map { [("lock.rotation", "When it locks again", $0)] } ?? [])
            + [("hand.raised", "If someone tries", tries), ("exclamationmark.triangle", "Its limit", limit)]
    }

    static let face = About("faceid", "Face Unlock",
        does: "Opens your Mac when it sees your face and your hand gesture. (If App Lock is on, it opens your locked apps too, with the same face and gesture.)",
        tries: "Another face won't open it. If Intruder Photo is on, it can take their picture.",
        limit: "A photo of you may fool face only. Add a hand gesture to make it safer. After a restart, macOS asks for your password once.")
    static let voice = About("waveform", "Voice Lock",
        does: "Locks your Mac when you say your phrase. Pause, say only the phrase, then pause again.",
        tries: "Another voice, or even a recording of you, can only lock your Mac. It can never open it.",
        limit: "It may miss you in a noisy room.")
    static let apps = About("square.grid.2x2", "App Lock",
        does: "The apps you choose open only with your face and gesture, or your PIN. You set the PIN when you lock your first app.",
        again: "When you quit or hide the app, close its last window, leave it for 5 minutes, or your Mac is opened without your face.",
        tries: "After a wrong gesture the camera tries again in 10 seconds, after a wrong face in 30. Your PIN works meanwhile. If they force quit ConvenLock, your whole Mac locks.",
        limit: "Notifications from a locked app can still show. A website in a normal browser tab can't be locked alone.")
    static let pin = About("number", "PIN",
        does: "Six numbers that stop others from opening, turning off or quitting ConvenLock. (If App Lock is on, it also opens your locked apps when your face doesn't work.)",
        tries: "Every wrong PIN takes their picture, if Intruder Photo is on. After 5, they have to wait 30 seconds. ConvenLock and each locked app count separately.",
        limit: "Someone who knows your Mac password can reset it. So can you, with Touch ID or your Mac password, if you forget it.")
    static let password = About("key", "Mac password",
        does: "Lets your face open your Mac. macOS has no face unlock for apps, so ConvenLock types your password for you.",
        tries: "The password stays in the Keychain on this Mac. ConvenLock never shows it to anyone.",
        limit: "If you change your Mac password, save the new one here too.")
    static let photo = About("camera", "Intruder Photo",
        does: "Takes a photo of people who try to get in, with what they did and when written on it. Click Save to keep a photo here, or to make a file you can send.",
        tries: "It takes the photo after every wrong PIN, a face that fails on a locked app, or a face that fails twice on your locked Mac.",
        limit: "It can't see anyone if the camera is covered, or if they click Cancel right away. If your face is right and only your gesture is wrong, it takes no photo.")
    static let force = About("shield", "Force-quit protection",
        does: "If someone force quits ConvenLock, your Mac locks and ConvenLock starts again. It turns on together with your PIN.",
        tries: "They end up at your lock screen, so they still need your face, Touch ID or password.",
        limit: "It locks your Mac once in 5 minutes. After 3 force quits in 10 minutes, ConvenLock stays closed and tells you. It can't stop a Mac expert.")
}

struct MainView: View {
    enum Popup: Equatable {
        case todo, face, voice, apps, chooser, pin, password, photo, force, history, settings, battery, terms, support, maker, tour
    }

    @ObservedObject var m: Monitor
    let height: CGFloat
    @ObservedObject private var guardian = AppGuard.shared
    @ObservedObject private var intruders = Intruders.shared
    @ObservedObject private var hints = HintPanel.shared
    @ObservedObject private var updates = Updates.shared
    @ObservedObject private var paint = Paint.shared
    @Environment(\.colorScheme) private var scheme
    @State private var popup: Popup?
    @State private var contentHeight: CGFloat = 300
    @State private var phrase = Monitor.shared.phrase
    @State private var installed: [InstalledApp] = []
    @State private var search = ""
    @State private var toast: String?
    @State private var confirmErase = false
    @State private var mailing = false  // the ways to send an email are showing
    @State private var copied = false
    @State private var confirmLogin = false
    @State private var checked = Date()  // refreshes the permission list
    private let clock = Timer.publish(every: 2, tolerance: 1, on: .main, in: .common).autoconnect()

    private var t: Theme { paint.theme(scheme) }

    var body: some View {
        ZStack {
            t.base
            if m.guiding { GuideView(m: m).id(m.guiding) } else { home(checked) }
            if let popup { layer { card(popup) } }
            if m.teaching {
                layer { TeachVoiceView(m: m).frame(width: 430).background(t.popup).clipShape(RoundedRectangle(cornerRadius: 16)) }
            }
            if let hint = hints.hint {
                HintView(hint: hint).padding(16).frame(maxHeight: .infinity, alignment: .bottom)
                    .transition(.move(edge: .bottom).combined(with: .opacity))
            } else if let toast {
                Text(toast).font(.system(size: 13, weight: .medium)).foregroundStyle(t.ink).multilineTextAlignment(.center)
                    .padding(.horizontal, 16).padding(.vertical, 9)
                    .background(t.popup, in: RoundedRectangle(cornerRadius: 12))
                    .overlay(RoundedRectangle(cornerRadius: 12).stroke(t.line))
                    .shadow(color: .black.opacity(0.25), radius: 10, y: 3)
                    .padding(16).frame(maxHeight: .infinity, alignment: .bottom)
                    .transition(.move(edge: .bottom).combined(with: .opacity))
                    .allowsHitTesting(false)
            }
        }
        .foregroundStyle(t.ink)
        .frame(width: 520, height: height)
        .animation(.spring(duration: 0.35), value: hints.hint)
        .animation(.easeOut(duration: 0.18), value: popup)
        .animation(.easeOut(duration: 0.18), value: m.teaching)
        .animation(.easeOut(duration: 0.2), value: toast)
        .onReceive(clock) { time in
            if NSApp.isActive { checked = time }
        }
        .onReceive(NotificationCenter.default.publisher(for: NSApplication.didBecomeActiveNotification)) { _ in
            checked = Date()
        }
        .onChange(of: m.phrase) { phrase = m.phrase }
        .onChange(of: m.guiding) { showTourOnce() }
        .onChange(of: m.status) { say(m.status) }
        .onAppear {
            phrase = m.phrase
            showTourOnce()
        }
        .alert("Turn off Launch at login?", isPresented: $confirmLogin) {
            Button("Turn Off", role: .destructive) { m.setLogin(false) }
            Button("Cancel", role: .cancel) {}
        } message: {
            Text("After a restart, nothing is protected until you open ConvenLock yourself.")
        }
        .alert("Erase everything ConvenLock saved?", isPresented: $confirmErase) {
            Button("Erase", role: .destructive) { m.eraseEverything() }
            Button("Cancel", role: .cancel) {}
        } message: {
            Text("This removes your saved face, gesture, voice, password, PIN, locked apps, photos and history from this Mac.")
        }
    }

    private func showTourOnce() {
        guard !m.guiding, !UserDefaults.standard.bool(forKey: "toured2") else { return }
        UserDefaults.standard.set(true, forKey: "toured2")
        popup = .tour
    }

    // A short message at the bottom that goes away by itself
    private func say(_ text: String) {
        guard text != "Ready" else { return }
        toast = text
        Task {
            try? await Task.sleep(for: .seconds(4))
            if toast == text { toast = nil }
        }
    }

    // MARK: Home
    private func home(_ time: Date) -> some View {
        ScrollView {
            VStack(spacing: 0) {
                top(needs.count)
                VStack(spacing: 15) {
                    locks
                    more
                    box {
                        row("gearshape", "App settings",
                            updates.newest.map { "Version \($0) is available" } ?? "Updates, launch at login, erase",
                            updates.newest == nil ? nil : .update) { open(.settings) }
                    }
                }
                .padding(.top, 19)
                Spacer(minLength: 16)
                bottom
            }
            .padding(.horizontal, 20)
            .frame(minHeight: height)
        }
        .scrollIndicators(.never)
        .scrollBounceBehavior(.basedOnSize)
        .accessibilityHidden(popup != nil)
    }

    private func top(_ missing: Int) -> some View {
        let nothing = !m.hasFace && m.voiceSamples.isEmpty && guardian.apps.isEmpty && !CodeLock.isSet
        let title = !m.enabled ? "ConvenLock is off" : nothing ? "Your Mac is not protected yet"
            : missing > 0 ? "Almost ready" : "Your Mac is protected"
        let text = nothing ? "Start with Face Unlock or Voice Lock"
            : !m.voice || m.voiceSamples.isEmpty ? "Lock it when you leave"
            : m.alwaysListen ? "Say your phrase when you leave" : "Press \(m.shortcutName) and say your phrase when you leave"
        return VStack(spacing: 0) {
            LogoLock().stroke(t.tint, style: StrokeStyle(lineWidth: 3, lineCap: .round, lineJoin: .round))
                .frame(width: 36, height: 50).opacity(m.enabled ? 1 : 0.45)
                .padding(.top, 20).padding(.bottom, 11)
                .accessibilityHidden(true)
            Text(title).font(.system(size: 21, weight: .semibold))
            if !m.enabled {
                Button("Turn On") { m.setEnabled(true) }.buttonStyle(AppButton(t: t, strong: true)).padding(.top, 6)
            } else if missing > 0 && !nothing {
                Button(missing == 1 ? "Finish the last step" : "Finish \(missing) steps") { open(.todo) }
                    .buttonStyle(AppButton(t: t, strong: true)).padding(.top, 6)
            } else {
                Text(text).font(.system(size: 13)).foregroundStyle(t.soft).padding(.top, 3)
            }
        }
        .multilineTextAlignment(.center)
        .frame(maxWidth: .infinity)
    }

    // What is still missing for the features that are on
    private var needs: [Monitor.Need] { m.unfinished.filter { $0.id == "login" } + m.needs }

    @ViewBuilder private var todo: some View {
        heading("checklist", "Finish setting up")
        if needs.isEmpty {
            tip("Everything is ready.")
        } else {
            group {
                ForEach(needs) { need in
                    action("exclamationmark.circle", need.title, need.detail, need.button, need.action)
                }
            }
        }
    }

    private func blocked(_ ids: String...) -> Bool { m.needs.contains { ids.contains($0.id) } }

    private var locks: some View {
        let faceOn = m.hasFace && m.auto, voiceOn = m.voice && !m.voiceSamples.isEmpty, count = guardian.apps.count
        return section("Lock systems") {
            box {
                row("faceid", "Face Unlock",
                    count > 0 ? "Opens your Mac and your locked apps" : "Opens your Mac",
                    !m.hasFace ? .setUp : !faceOn ? .off : blocked("password", "typing", "camera") ? .waiting : .on) { open(.face) }
                rule(44)
                row("waveform", "Voice Lock",
                    m.voiceSamples.isEmpty ? "Locks your Mac when you say a phrase"
                        : m.alwaysListen ? "Say \u{201C}\(m.phrase)\u{201D}" : "Press \(m.shortcutName), then speak",
                    m.voiceSamples.isEmpty ? .setUp : !voiceOn ? .off : blocked("voice") ? .waiting : .on) { open(.voice) }
                rule(44)
                row("square.grid.2x2", "App Lock",
                    count == 0 ? "Only you can open the apps you choose" : count == 1 ? "1 app is locked" : "\(count) apps are locked",
                    count == 0 ? .setUp : .on) { open(.apps) }
                rule(44)
                row("number", "PIN", count > 0 ? "Protects ConvenLock and your locked apps" : "Protects ConvenLock",
                    CodeLock.isSet ? .on : .setUp) { open(.pin) }
                rule(44)
                row("key", "Mac password", "Lets your face open your Mac", m.hasPassword ? .saved : .setUp) { open(.password) }
            }
        }
    }

    private var more: some View {
        let photos = intruders.list.filter { !$0.kept }.count
        return section("Additional security") {
            box {
                row("camera", "Intruder Photo", photos == 0 ? "See who tried to get in" : "Someone tried to get in",
                    photos > 0 ? .photos(photos) : intruders.on ? .on : .off) { open(.photo) }
                rule(44)
                row("shield", "Force-quit protection",
                    CodeLock.isSet ? "Locks your Mac if someone force quits" : "Turns on with your PIN",
                    CodeLock.isSet ? .on : .off) { open(.force) }
                rule(44)
                row("clock.arrow.circlepath", "History", m.activity.first?.short ?? "Nothing yet", nil) { open(.history) }
            }
        }
    }

    private var bottom: some View {
        VStack(spacing: 12) {
            HStack(spacing: 12) {
                Button("Terms & Conditions") { open(.terms) }
                Button("Contact Support") { open(.support) }
                Button("Quit") { NSApp.terminate(nil) }
            }
            .buttonStyle(AppButton(t: t, height: 34, wide: true))
            Button { open(.maker) } label: {
                VStack(spacing: 2) {
                    Text("Made by").font(.system(size: 12.5)).foregroundStyle(t.soft)
                    Text("Manav Swarnkar").font(.system(size: 18.5, weight: .medium)).foregroundStyle(t.tint)
                }
                .contentShape(Rectangle())
            }
            .buttonStyle(.plain)
            .help("Why I made this")
            .accessibilityLabel("Made by Manav Swarnkar. Why I made this")
        }
        .padding(.bottom, 14)
    }

    // MARK: Pieces
    private enum Mark { case on, saved, off, setUp, waiting, update, photos(Int) }

    private func row(_ icon: String, _ title: String, _ detail: String, _ mark: Mark?, _ act: @escaping () -> Void) -> some View {
        Button(action: act) {
            HStack(spacing: 12) {
                symbol(icon)
                words(title, detail)
                Spacer(minLength: 8)
                Group {
                    switch mark {
                    case .on: Text("On").foregroundStyle(t.good)
                    case .saved: Text("Saved").foregroundStyle(t.good)
                    case .off: Text("Off").foregroundStyle(t.soft)
                    case .setUp: Text("Set up").foregroundStyle(t.link)
                    case .waiting: Text("Not finished").foregroundStyle(t.warn)
                    case .update: Text("Update").foregroundStyle(t.link)
                    case .photos(let count): Text(count == 1 ? "1 photo" : "\(count) photos").foregroundStyle(t.warn)
                    case nil: EmptyView()
                    }
                }
                .font(.system(size: 13, weight: .medium))
                Image(systemName: "chevron.right").font(.system(size: 11, weight: .semibold)).foregroundStyle(t.soft)
            }
            .padding(.horizontal, 12)
            .frame(height: 51)
            .contentShape(Rectangle())
        }
        .buttonStyle(.plain)
    }

    private func action(_ icon: String, _ title: String, _ detail: String, _ button: String, _ act: @escaping () -> Void) -> some View {
        HStack(spacing: 12) {
            symbol(icon)
            words(title, detail)
            Spacer(minLength: 8)
            Button(button, action: act).buttonStyle(AppButton(t: t, strong: true))
        }
        .padding(.horizontal, 12).padding(.vertical, 6)
    }

    private func symbol(_ name: String) -> some View {
        Image(systemName: name).font(.system(size: 17)).foregroundStyle(t.tint).frame(width: 22)
    }

    private func words(_ title: String, _ detail: String) -> some View {
        VStack(alignment: .leading, spacing: 2) {
            Text(title).font(.system(size: 14.5, weight: .medium))
            Text(detail).font(.system(size: 12.5)).foregroundStyle(t.soft).lineLimit(2)
        }
        .multilineTextAlignment(.leading)
    }

    private func rule(_ inset: CGFloat) -> some View { t.line.frame(height: 1).padding(.leading, inset) }

    private func box<V: View>(@ViewBuilder _ content: () -> V) -> some View {
        VStack(spacing: 0, content: content)
            .background(t.card, in: RoundedRectangle(cornerRadius: 12))
            .overlay(RoundedRectangle(cornerRadius: 12).stroke(t.line, lineWidth: t.dark ? 1 : 0))
            .shadow(color: t.shadow, radius: 7, y: 3)
    }

    private func section<V: View>(_ title: String, @ViewBuilder _ content: () -> V) -> some View {
        VStack(alignment: .leading, spacing: 7) {
            Text(title).font(.system(size: 12.5, weight: .medium)).foregroundStyle(t.soft).padding(.leading, 8)
                .accessibilityAddTraits(.isHeader)
            content()
        }
    }

    // MARK: Pop-ups
    private func open(_ next: Popup) {
        if next == .chooser {
            search = ""
            let own = Bundle.main.bundleIdentifier ?? ""
            Task { installed = await Task.detached { InstalledApp.all(except: own) }.value }
        }
        popup = next
    }

    // Where Done leads: these open from another pop-up
    private func close() {
        switch popup {
        case .chooser: popup = .apps
        case .battery: popup = .voice
        default: popup = nil
        }
    }

    // Dims the window and keeps clicks away from what is behind
    private func layer<V: View>(@ViewBuilder _ content: () -> V) -> some View {
        ZStack {
            Color.black.opacity(t.dark ? 0.55 : 0.28).contentShape(Rectangle()).onTapGesture {}
            content().shadow(color: .black.opacity(0.35), radius: 24, y: 8)
        }
        .transition(.opacity)
    }

    private func card(_ popup: Popup) -> some View {
        let limit = height - 100
        let tall = popup == .chooser || popup == .terms
        return VStack(spacing: 0) {
            if popup == .tour {
                TourView(t: t) { self.popup = nil }
            } else {
                ScrollView {
                    VStack(alignment: .leading, spacing: 16) { inside(popup) }
                        .padding(22)
                        .frame(maxWidth: .infinity, alignment: .leading)
                        .onGeometryChange(for: CGFloat.self) { $0.size.height } action: { contentHeight = $0 }
                }
                .scrollBounceBehavior(.basedOnSize)
                .frame(height: tall ? limit : min(contentHeight, limit))
                .id(popup)
                rule(0)
                HStack {
                    Spacer()
                    Button(popup == .chooser || popup == .battery ? "Back" : "Done", action: close)
                        .buttonStyle(AppButton(t: t, strong: true, height: 30))
                        .keyboardShortcut(.cancelAction)
                }
                .padding(.horizontal, 22).padding(.vertical, 12)
            }
        }
        .frame(width: 440)
        .background(t.popup)
        .clipShape(RoundedRectangle(cornerRadius: 16))
        .overlay(RoundedRectangle(cornerRadius: 16).stroke(t.line, lineWidth: t.dark ? 1 : 0))
        .accessibilityAddTraits(.isModal)
    }

    @ViewBuilder private func inside(_ popup: Popup) -> some View {
        switch popup {
        case .todo: todo
        case .face: about(.face); faceSettings
        case .voice: about(.voice); voiceSettings
        case .apps: about(.apps); appSettings
        case .chooser: chooser
        case .pin: about(.pin); pinSettings
        case .password: about(.password); passwordSettings
        case .photo: about(.photo); photoSettings
        case .force:
            about(.force)
            group {
                line("Force-quit protection") {
                    value(CodeLock.isSet ? "On" : "Off")
                    if !CodeLock.isSet { small("Set a PIN…") { CodeLock.choose() } }
                }
            }
        case .history: history
        case .settings: settings
        case .battery: battery
        case .terms: TermsView(t: t)
        case .support: support
        case .maker: MakerNote(t: t)
        case .tour: EmptyView()
        }
    }

    private func heading(_ icon: String, _ title: String) -> some View {
        HStack(spacing: 10) {
            Image(systemName: icon).font(.system(size: 20)).foregroundStyle(t.tint)
            Text(title).font(.system(size: 19, weight: .semibold)).accessibilityAddTraits(.isHeader)
        }
    }

    @ViewBuilder private func about(_ about: About) -> some View {
        heading(about.icon, about.title)
        VStack(alignment: .leading, spacing: 12) {
            ForEach(about.points, id: \.title) { point in
                HStack(alignment: .top, spacing: 10) {
                    Image(systemName: point.icon).font(.system(size: 14)).foregroundStyle(t.tint).frame(width: 20)
                    VStack(alignment: .leading, spacing: 2) {
                        Text(point.title).font(.system(size: 13.5, weight: .semibold))
                        Text(point.text).font(.system(size: 13)).foregroundStyle(t.soft)
                            .fixedSize(horizontal: false, vertical: true)
                    }
                }
                .accessibilityElement(children: .combine)
            }
        }
    }

    private func group<V: View>(@ViewBuilder _ content: () -> V) -> some View {
        VStack(alignment: .leading, spacing: 0, content: content)
            .padding(.vertical, 4)
            .frame(maxWidth: .infinity, alignment: .leading)
            .background(t.inset, in: RoundedRectangle(cornerRadius: 10))
    }

    private func line<V: View>(_ title: String, @ViewBuilder _ content: () -> V) -> some View {
        HStack(spacing: 8) {
            Text(title).font(.system(size: 13.5)).fixedSize(horizontal: false, vertical: true)
            Spacer(minLength: 8)
            content()
        }
        .padding(.horizontal, 12)
        .frame(minHeight: 40)
    }

    private func value(_ text: String) -> some View {
        Text(text).font(.system(size: 13)).foregroundStyle(t.soft).multilineTextAlignment(.trailing)
    }

    private func small(_ title: String, _ act: @escaping () -> Void) -> some View {
        Button(title, action: act).buttonStyle(AppButton(t: t, height: 26))
    }

    private func toggle(_ title: String, _ on: Binding<Bool>) -> some View {
        line(title) { Toggle(title, isOn: on).labelsHidden().toggleStyle(.switch).controlSize(.small) }
    }

    private func tip(_ text: String) -> some View {
        Text(text).font(.system(size: 12.5)).foregroundStyle(t.soft).fixedSize(horizontal: false, vertical: true)
    }

    private var faceSettings: some View {
        group {
            line("Opens with") {
                value(!m.hasFace ? "Not set up" : m.handsWanted == 0 ? "Face only"
                      : m.handsWanted == 1 ? "Face and one hand" : "Face and two hands")
                small(m.hasFace ? "Change…" : "Set Up…") { m.openRecorder() }
            }
            toggle("Open my Mac when it sees me", Binding(
                get: { m.auto && m.hasFace }, set: { $0 && !m.hasFace ? m.openRecorder() : m.setAuto($0) }))
            line("Mac password") {
                value(m.hasPassword ? "Saved" : "Not saved")
                small(m.hasPassword ? "Open" : "Save…") { if m.hasPassword { open(.password) } else { m.savePassword() } }
            }
        }
    }

    private var passwordSettings: some View {
        group {
            line("Mac password") {
                value(m.hasPassword ? "Saved" : "Not saved")
                small(m.hasPassword ? "Change…" : "Save…") { m.savePassword() }
            }
            line("Accessibility permission") {
                value(m.canType ? "Allowed" : "Needed to type it")
                if !m.canType { small("Allow…") { m.allowTyping() } }
            }
        }
    }

    private func savePhrase() {
        if m.savePhrase(phrase) { phrase = m.phrase }
    }

    // Your phrase stands out in the last words it heard
    private var lastHeard: AttributedString {
        guard !m.lastWords.isEmpty else { return AttributedString("Nothing yet") }
        var text = AttributedString(m.lastWords)
        if m.lastMatched {
            let part = text.range(of: m.phrase) ?? text.startIndex..<text.endIndex
            text[part].backgroundColor = t.ink
            text[part].foregroundColor = t.popup
        }
        return text
    }

    @ViewBuilder private var voiceSettings: some View {
        group {
            line("Phrase") {
                TextField("Phrase", text: $phrase, prompt: Text("please lock the mac"))
                    .labelsHidden().textFieldStyle(.roundedBorder).frame(width: 190).onSubmit(savePhrase)
                small("Save", savePhrase).disabled(PhraseListener.words(phrase) == m.phrase)
            }
            if PhraseListener.words(phrase) != m.phrase {
                PhraseAdvice(phrase: phrase).padding(.horizontal, 12).padding(.bottom, 8)
            }
            line("Your voice") {
                value(m.voiceSamples.isEmpty ? "Not saved" : "Saved")
                small(m.voiceSamples.isEmpty ? "Teach…" : "Teach Again…") { m.teachVoice() }
            }
            toggle("Lock when I say the phrase", Binding(
                get: { m.voice && !m.voiceSamples.isEmpty }, set: { m.setVoice($0) }))
            if m.voice && !m.voiceSamples.isEmpty {
                line("Listen") {
                    Picker("Listen", selection: Binding(get: { m.alwaysListen }, set: { m.setAlwaysListen($0) })) {
                        Text("All the time").tag(true)
                        Text("After I press the shortcut").tag(false)
                    }
                    .labelsHidden().fixedSize()
                }
                if m.alwaysListen {
                    toggle("Pause on battery", Binding(get: { m.pauseOnBattery }, set: { m.setPauseOnBattery($0) }))
                } else {
                    line("Shortcut") {
                        Picker("Shortcut", selection: Binding(get: { m.shortcut }, set: { m.setShortcut($0) })) {
                            ForEach(Shortcut.choices, id: \.key) { Text($0.name).tag($0.key) }
                        }
                        .labelsHidden().fixedSize()
                    }
                }
            }
            line("Battery") { small("Battery Usage") { open(.battery) } }
        }
        if m.voice && !m.voiceSamples.isEmpty {
            tip(m.alwaysListen ? "It checks that the voice is yours. Sound stays on this Mac and is never saved."
                : "The microphone stays off until you press the shortcut. Then the right words are enough, from any voice.")
            group {
                line("Microphone") { value(m.voiceState) }
                line("Last heard") { Text(lastHeard).font(.system(size: 13, weight: .semibold)).multilineTextAlignment(.trailing) }
                line("Result") { value(m.lastSound) }
            }
        }
    }

    @ViewBuilder private var appSettings: some View {
        group {
            ForEach(guardian.apps, id: \.self) { id in
                HStack(spacing: 10) {
                    Image(nsImage: AppGuard.icon(id)).resizable().frame(width: 24, height: 24)
                    Text(AppGuard.name(id)).font(.system(size: 13.5))
                    Spacer(minLength: 8)
                    small("Unlock") { guardian.removeApp(id) }
                }
                .padding(.horizontal, 12).frame(minHeight: 40)
            }
            line(guardian.apps.isEmpty ? "No locked apps yet" : "Lock more apps") {
                Button("Choose Apps…") { if guardian.ready() { open(.chooser) } }
                    .buttonStyle(AppButton(t: t, strong: guardian.apps.isEmpty, height: 26))
            }
        }
    }

    @ViewBuilder private var chooser: some View {
        heading("square.grid.2x2", "Choose apps to lock")
        tip("A website you saved as an app shows here too, if it opens in its own window. If it opens as a normal tab, it can't be locked alone, so lock the browser instead.")
        TextField("Search", text: $search, prompt: Text("Search apps")).textFieldStyle(.roundedBorder).labelsHidden()
        let shown = installed.filter { search.isEmpty || $0.name.localizedCaseInsensitiveContains(search) }
        if installed.isEmpty {
            ProgressView().controlSize(.small).frame(maxWidth: .infinity)
        } else if shown.isEmpty {
            tip("No app has that name.")
        } else {
            LazyVStack(spacing: 0) {
                ForEach(shown) { app in
                    let locked = guardian.apps.contains(app.id)
                    HStack(spacing: 10) {
                        Image(nsImage: NSWorkspace.shared.icon(forFile: app.path)).resizable().frame(width: 26, height: 26)
                        VStack(alignment: .leading, spacing: 0) {
                            Text(app.name).font(.system(size: 13.5))
                            if app.web { Text("Web app").font(.system(size: 11.5)).foregroundStyle(t.soft) }
                        }
                        Spacer(minLength: 8)
                        Toggle("Lock \(app.name)", isOn: Binding(
                            get: { locked }, set: { $0 ? guardian.lockApp(app.id) : guardian.removeApp(app.id) }))
                            .labelsHidden().toggleStyle(.switch).controlSize(.small)
                    }
                    .padding(.horizontal, 12).frame(height: 42)
                }
            }
            .padding(.vertical, 4)
            .background(t.inset, in: RoundedRectangle(cornerRadius: 10))
        }
    }

    private var pinSettings: some View {
        group {
            line("6-digit PIN") {
                value(CodeLock.isSet ? "On" : "Off")
                small(CodeLock.isSet ? "Change…" : "Set…") { CodeLock.choose() }
                if CodeLock.isSet {
                    small("Turn Off…") {
                        guard guardian.apps.isEmpty else { return m.status = "Unlock your apps in App Lock first. They need the PIN" }
                        if CodeLock.ask("To turn off the PIN") { CodeLock.remove() }
                    }
                }
            }
        }
    }

    @ViewBuilder private var photoSettings: some View {
        group {
            toggle("Take a photo of wrong tries", Binding(get: { intruders.on }, set: { on in
                if on { m.askForCamera { Intruders.shared.set(true) } }
                else if CodeLock.ask("To turn off Intruder Photo") { Intruders.shared.set(false) }
            }))
        }
        if intruders.list.isEmpty {
            tip("No photos. They stay on this Mac and delete themselves after 12 hours, unless you click Save.")
        } else {
            ScrollList(t: t, limit: 270) {  // about three and a half photos, so it shows that there are more
                ForEach(intruders.list) { IntruderRow(item: $0, t: t) }
            }
        }
    }

    // MARK: History
    private struct Entry: Identifiable {
        let id: UUID
        let date: Date
        var event: Activity?
        var photo: Intruder?
        var kept: Bool { event?.saved ?? photo?.kept ?? false }
    }

    @ViewBuilder private var history: some View {
        let all = (m.activity.map { Entry(id: $0.id, date: $0.date, event: $0) }
            + intruders.list.map { Entry(id: $0.id, date: $0.date, photo: $0) }).sorted { $0.date > $1.date }
        let kept = all.filter(\.kept), fresh = all.filter { !$0.kept }
        heading("clock.arrow.circlepath", "History")
        tip("Everything here deletes itself after 12 hours. Click Save to keep one.")
        if all.isEmpty { tip("Nothing has happened yet.") }
        let room = height - 400  // what is left for the lists on this screen
        if !kept.isEmpty { entries("Saved", kept, fresh.isEmpty ? room : room * 0.35) }
        if !fresh.isEmpty { entries("Recent", fresh, kept.isEmpty ? room : room * 0.65) }
        if m.activity.contains(where: { !$0.saved }) {
            small("Clear Recent") { m.clearActivity() }
        }
    }

    private func entries(_ title: String, _ list: [Entry], _ limit: CGFloat) -> some View {
        VStack(alignment: .leading, spacing: 6) {
            Text(title).font(.system(size: 13, weight: .semibold))
            ScrollList(t: t, limit: limit) {
                ForEach(list) { entry in
                    if let photo = entry.photo { IntruderRow(item: photo, t: t) }
                    if let event = entry.event {
                        HStack(alignment: .top, spacing: 10) {
                            Image(systemName: event.good ? "checkmark.circle" : "exclamationmark.circle")
                                .font(.system(size: 14)).foregroundStyle(event.good ? t.good : t.warn).frame(width: 18)
                            VStack(alignment: .leading, spacing: 1) {
                                Text(event.title).font(.system(size: 13.5, weight: .medium))
                                Text(event.detail).font(.system(size: 12)).foregroundStyle(t.soft)
                                Text(event.time).font(.system(size: 12)).foregroundStyle(t.soft)
                            }
                            .fixedSize(horizontal: false, vertical: true)
                            Spacer(minLength: 8)
                            if !event.saved { small("Save") { m.keep(event.id) } }
                            small("Delete") { m.deleteActivity(event.id) }
                        }
                        .padding(.horizontal, 12).padding(.vertical, 8)
                    }
                }
            }
        }
    }

    // MARK: Settings
    @ViewBuilder private var settings: some View {
        heading("gearshape", "App settings")
        group {
            toggle("ConvenLock is on", Binding(get: { m.enabled }, set: { m.setEnabled($0) }))
            toggle("Launch at login", Binding(
                get: { m.atLogin }, set: { if $0 { m.setLogin(true) } else { confirmLogin = true } }))
            line("Lock this Mac now") { small("Lock Now") { m.lockMac() } }
        }
        tip("Keep Launch at login on. After a restart, type your Mac password once. Then your face and voice work by themselves.")
        group {
            line("Version \(Updates.current)") {
                if updates.newest != nil { small("Download…") { updates.openPage() } }
                else { small("Check for Updates") { updates.check(asked: true) } }
            }
            toggle("Check once a day", Binding(get: { updates.on }, set: { updates.set($0) }))
        }
        group {
            line("What it can do") { small("Show Tour") { popup = .tour } }
            line("Setup guide") {
                small("Open Guide") {
                    popup = nil
                    m.guiding = true
                }
            }
            line("Everything ConvenLock saved") { small("Erase…") { confirmErase = true } }
        }
    }

    @ViewBuilder private var battery: some View {
        let always = m.alwaysListen && m.voice && !m.voiceSamples.isEmpty
        heading("battery.75percent", "Battery Usage")
        tip("An estimate for the whole app, as part of a full battery, on a 14-inch MacBook Pro. Your Mac may use more or less.")
        group {
            line("10 hours with your settings") { Text("about \(Estimate.text(Estimate.total(always)))").font(.system(size: 13.5, weight: .semibold)) }
            line("Likely range") { value(always ? "1% to 5%" : "0.1% to 1%") }
        }
        group {
            if always {
                line("Listening in a quiet room") { value(Estimate.text(Estimate.quiet)) }
                line("Checking voices around you") { value(Estimate.text(Estimate.voices)) }
            } else {
                line("Listening after the shortcut") { value(Estimate.text(0)) }
            }
            line("Opening your Mac 20 times") { value(Estimate.text(Estimate.mac)) }
            line("Opening locked apps 30 times") { value(Estimate.text(Estimate.apps)) }
            line("App Lock, waiting") { value(Estimate.text(Estimate.waiting)) }
        }
        tip(always ? "To use less, set Listen to \u{201C}After I press the shortcut\u{201D} in Voice Lock. That is about \(Estimate.text(Estimate.total(false))) in total."
            : "Locking more apps does not use more battery.")
    }

    @ViewBuilder private var support: some View {
        heading("envelope", "Contact Support")
        VStack(alignment: .leading, spacing: 10) {
            Text("Need help? Sorry if something in the app gave you trouble.")
            Text("If you found a bug, or you want to know what a feature does or what else the app can do, just mail me. I'll try to help.")
            Text("Have feedback or an idea for the app? I'd love to hear that too.")
            Text("– Manav").foregroundStyle(t.soft)
        }
        .font(.system(size: 14)).fixedSize(horizontal: false, vertical: true)
        .onAppear { mailing = false; copied = false }
        if mailing {
            HStack(spacing: 8) {
                Button("Open Mail App") { Support.openApp() }
                Button("Open Gmail in Browser") { Support.openGmail() }
            }
            .buttonStyle(AppButton(t: t, strong: true, height: 34, wide: true))
            HStack(spacing: 8) {
                Text(Support.address).font(.system(size: 13)).textSelection(.enabled).lineLimit(1).minimumScaleFactor(0.8)
                Spacer(minLength: 0)
                Button(copied ? "Copied" : "Copy") {
                    NSPasteboard.general.clearContents()
                    copied = NSPasteboard.general.setString(Support.address, forType: .string)
                }
                .buttonStyle(AppButton(t: t))
            }
        } else {
            Button { mailing = true } label: { Label("Mail Me", systemImage: "envelope") }
                .buttonStyle(AppButton(t: t, strong: true, height: 34, wide: true))
        }
    }
}

// Opens a new email with the versions already written, so nobody has to look them up
enum Support {
    static let address = "codinghahahahaahhaa@gmail.com"
    private static var subject: String { "ConvenLock \(Updates.current)" }
    private static var body: String {
        let system = ProcessInfo.processInfo.operatingSystemVersion
        return "\n\n\nConvenLock \(Updates.current), macOS \(system.majorVersion).\(system.minorVersion).\(system.patchVersion)"
    }

    static func openGmail() {
        var gmail = URLComponents(string: "https://mail.google.com/mail/")
        gmail?.queryItems = [URLQueryItem(name: "view", value: "cm"), URLQueryItem(name: "to", value: address),
                             URLQueryItem(name: "su", value: subject), URLQueryItem(name: "body", value: body)]
        if let url = gmail?.url { NSWorkspace.shared.open(url) }
    }

    static func openApp() {
        var mail = URLComponents()
        mail.scheme = "mailto"
        mail.path = address
        mail.queryItems = [URLQueryItem(name: "subject", value: subject), URLQueryItem(name: "body", value: body)]
        guard let url = mail.url else { return }
        let space = NSWorkspace.shared
        let apple = "com.apple.mail"
        func id(_ app: URL) -> String? { Bundle(url: app)?.bundleIdentifier }
        // First the mail app chosen in macOS, if it is not Apple Mail
        if let app = space.urlForApplication(toOpen: url), id(app) != apple, space.open(url) { return }
        // Then any other mail app. Browsers can open mail links too, so leave them out.
        let browsers = URL(string: "https://example.com").map { space.urlsForApplications(toOpen: $0) } ?? []
        if let app = space.urlsForApplications(toOpen: url).first(where: { id($0) != apple && !browsers.contains($0) }) {
            space.open([url], withApplicationAt: app, configuration: NSWorkspace.OpenConfiguration())
            return
        }
        if !space.open(url) { openGmail() }  // Apple Mail
    }
}

// The whole app in about 30 seconds
struct TourView: View {
    let t: Theme
    let done: () -> Void
    @State private var page = 0

    private let pages: [(icon: String, title: String, text: String, tries: String, stopped: String)] = [
        ("waveform", "Say it. Your Mac locks.", "Walking away? Say your phrase.",
         "Someone plays a recording of you", "It can only lock your Mac, never open it"),
        ("faceid", "Look at it. Your Mac opens.", "It knows your face and your hand gesture.",
         "Someone shows a photo of you", "A photo has no hand gesture, so add one"),
        ("square.grid.2x2", "Lock your apps too.", "Only your face or your PIN opens them.",
         "Someone opens an app you left open", "After 5 minutes it hides and asks again"),
        ("number", "Set a PIN.", "Six numbers that only you know.",
         "Someone guesses again and again", "After 5 wrong tries they have to wait 30 seconds"),
        ("shield", "It protects itself.", "This turns on with your PIN.",
         "Someone force quits ConvenLock", "Your Mac locks and ConvenLock starts again"),
        ("camera", "See who tried.", "Turn on Intruder Photo.",
         "Someone tries to get in", "You get their photo, with what they did and when"),
        ("key", "You can always get in.", "Touch ID and your Mac password always work.",
         "A Mac expert tries hard", "ConvenLock may not stop them. It is made to keep friends and family out")
    ]

    var body: some View {
        let now = pages[page]
        VStack(spacing: 0) {
            VStack(spacing: 14) {
                Image(systemName: now.icon).font(.system(size: 44, weight: .light)).foregroundStyle(t.tint)
                    .frame(width: 104, height: 104).background(t.inset, in: Circle())
                Text(now.title).font(.system(size: 23, weight: .semibold))
                Text(now.text).font(.system(size: 15)).foregroundStyle(t.soft)
                VStack(alignment: .leading, spacing: 10) {
                    Label { Text(now.tries) } icon: { Image(systemName: "hand.raised").foregroundStyle(t.warn).frame(width: 22) }
                    Label { Text(now.stopped).fontWeight(.medium) } icon: {
                        Image(systemName: "lock").foregroundStyle(t.good).frame(width: 22)
                    }
                }
                .font(.system(size: 13.5)).multilineTextAlignment(.leading)
                .fixedSize(horizontal: false, vertical: true)
                .padding(14).frame(maxWidth: .infinity, alignment: .leading)
                .background(t.inset, in: RoundedRectangle(cornerRadius: 12))
                .padding(.top, 6)
            }
            .multilineTextAlignment(.center)
            .padding(.horizontal, 28)
            .frame(maxWidth: .infinity, maxHeight: .infinity)
            .id(page)
            .transition(.opacity)

            HStack(spacing: 7) {
                ForEach(pages.indices, id: \.self) { i in
                    Circle().fill(i == page ? t.tint : t.line).frame(width: 7, height: 7)
                }
            }
            .accessibilityElement()
            .accessibilityLabel("Page \(page + 1) of \(pages.count)")

            HStack {
                Button(page > 0 ? "Back" : "Skip") {
                    if page > 0 { withAnimation { page -= 1 } } else { done() }
                }
                .buttonStyle(AppButton(t: t, height: 32))
                Spacer()
                Button(page == pages.count - 1 ? "Done" : "Next") {
                    if page == pages.count - 1 { done() } else { withAnimation { page += 1 } }
                }
                .buttonStyle(AppButton(t: t, strong: true, height: 32))
                .keyboardShortcut(.defaultAction)
            }
            .padding(20)
        }
        .frame(height: 470)
        .background {  // Esc closes it
            Button("Close", action: done).keyboardShortcut(.cancelAction).opacity(0).accessibilityHidden(true)
        }
    }
}

// A short note from the maker
struct MakerNote: View {
    let t: Theme

    var body: some View {
        VStack(alignment: .leading, spacing: 10) {
            Text("Why I made this").font(.system(size: 19, weight: .semibold))
            Text("So basically, Macs don't have Face ID. And I really wanted it on mine. So I just made it myself.")
            Text("Now I just say my phrase and it locks. I come back, it sees my face, and it's open. I don't have to type my password again and again.")
            Text("Then I thought, what about my apps? So I added a lock for them too, and a PIN. And if someone tries to get in, it can take their photo. So you'll know who it was.")
            Text("I really liked it, so I'm giving it to everyone, for free. Just try it once, you'll get it.")
            Text("Manav Swarnkar").font(.system(size: 17, weight: .medium)).foregroundStyle(t.tint).padding(.top, 4)
        }
        .font(.system(size: 14))
        .fixedSize(horizontal: false, vertical: true)
    }
}

struct TermsView: View {
    let t: Theme

    private let terms: [(title: String, text: String)] = [
        ("Using ConvenLock", "By using ConvenLock you agree to these terms. If you do not agree, quit the app and move it to the Trash."),
        ("What it does", "ConvenLock locks your Mac when it hears your phrase, and unlocks it when it sees your face, with or without a hand gesture, as you choose. To unlock, it types the Mac password you saved. It can also lock the apps you choose, ask for a 6-digit PIN, take photos of people who try to get in, and lock your Mac if someone force quits it."),
        ("Convenience, not strong security", "Face, gesture and voice checks can make mistakes. A photo, a video, a recording or a person who looks or sounds like you may fool them. Using your face alone is the weakest choice. Do not rely on ConvenLock to protect sensitive information. Keep your password and Touch ID as a backup."),
        ("Your responsibility", "Use ConvenLock only on a Mac you own or are allowed to manage, and record only your own face and voice, or those of someone who has agreed. Check your employer's or school's rules before using it on their Mac."),
        ("Your data", "Everything stays on this Mac. Your password is kept in the macOS Keychain. Your face, gesture and voice are stored as numbers in the app's settings, and the history and photos delete themselves after 12 hours, except what you save. ConvenLock sends nothing to its developer. Once a day it asks GitHub for the newest version number, which you can turn off in App settings. If you set a 6-digit PIN, only a scrambled form of it is saved. You can delete it all with Erase in App settings. If you mail for support, only what you write and the version numbers in the mail are sent."),
        ("Camera and microphone", "The camera runs while you record, for short periods while the Mac is locked, and when you open an app that you chose to lock. While an app's lock screen is showing, the camera opens again by itself after a failed check, up to 10 checks in a row. The microphone runs while you teach your phrase, and while voice lock is on, the Mac is unlocked and its screen is awake. Only sounds that match your voice are turned into words, on this Mac. If you choose the shortcut instead, the microphone runs only from the shortcut until the Mac locks or you press it again, and what is said in that time is turned into words, whoever says it. Recordings are not saved. If you turn on Intruder Photo, the camera also takes a photo after every wrong PIN, whoever types it, and after a failed face check. What happened and when is written on the photo. Photos stay on this Mac and are deleted after 12 hours, unless you save them. Files you make with Download are yours to keep, share and delete. Tell people who share your Mac, and check your local rules about taking photos of others."),
        ("After a restart", "macOS always asks for your password after a restart, shutdown or logout. ConvenLock works only after you have logged in."),
        ("No warranty", "ConvenLock is provided as is, without any warranty. As far as the law allows, the developer is not liable for lost data, lost access, unauthorized access or any other damage that comes from using it."),
        ("Other people's work", "Face recognition uses FaceNet from facenet-pytorch (MIT License), trained on VGGFace2. Voice recognition uses the WeSpeaker ResNet34-LM model, trained on VoxCeleb, under CC BY 4.0, converted to Core ML."),
        ("Changes", "These terms may change in a new version of the app. The current terms are always shown here.")
    ]

    var body: some View {
        Text("Terms & Conditions").font(.system(size: 19, weight: .semibold))
        ForEach(terms, id: \.title) { item in
            VStack(alignment: .leading, spacing: 3) {
                Text(item.title).font(.system(size: 13.5, weight: .semibold))
                Text(item.text).font(.system(size: 13)).foregroundStyle(t.soft)
                    .fixedSize(horizontal: false, vertical: true)
            }
        }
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
            let height = min(833, (NSScreen.main?.visibleFrame.height ?? 868) - 44)  // the title bar is above this
            let w = NSWindow(contentRect: NSRect(x: 0, y: 0, width: 520, height: height),
                             styleMask: [.titled, .closable, .miniaturizable], backing: .buffered, defer: false)
            w.isReleasedWhenClosed = false
            w.title = "ConvenLock"
            w.titlebarSeparatorStyle = .line
            let view = NSHostingView(rootView: MainView(m: Monitor.shared, height: height))
            view.sizingOptions = []
            w.contentView = view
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
        MenuBarExtra {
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
        } label: {
            Image(nsImage: MenuIcon.image(!monitor.enabled ? .off : monitor.needs.isEmpty ? .none : .attention))
                .accessibilityLabel("ConvenLock")
        }
    }
}
