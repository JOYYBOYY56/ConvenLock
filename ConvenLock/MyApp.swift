import SwiftUI
import Combine
import Security
import AVFoundation
import Vision
import CoreML
import CoreImage
import ServiceManagement
import Speech
import CoreAudio
import CoreMedia
import Carbon.HIToolbox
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
    private lazy var model: MLModel? = Bundle.main.url(forResource: "VoiceNet", withExtension: "mlmodelc")
        .flatMap { try? MLModel(contentsOf: $0, configuration: Self.exact) }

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
            if self.session.inputs.isEmpty {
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
            self.session.startRunning()
            self.saveWakeups()
        }
    }

    // Bigger pieces of sound mean the processor wakes about 12 times a second instead of about 90.
    // This setting belongs to this app only; other apps keep their own.
    private func saveWakeups() {
        guard let name = (session.inputs.first as? AVCaptureDeviceInput)?.device.uniqueID else { return }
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
            if self.session.isRunning { self.session.stopRunning() }
        }
    }

    func captureOutput(_ output: AVCaptureOutput, didOutput sound: CMSampleBuffer,
                       from connection: AVCaptureConnection) {
        guard running else { return }
        let heard = Self.samples(sound)
        if !rules.teaching || recording != nil { clip += heard }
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
        } else if speaking {
            if time - lastLoud > 0.55 {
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

    // Removes rumble from fans, traffic and the desk before loudness is measured
    private static func withoutHum(_ sound: [Float], _ state: inout [Float]) -> [Float] {
        let keep: Float = 0.944  // about 150 Hz at 16 kHz, applied twice
        return sound.map { value in
            state[1] = keep * (state[1] + value - state[0])
            state[0] = value
            state[3] = keep * (state[3] + state[1] - state[2])
            state[2] = state[1]
            return state[3]
        }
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
        onHeard?(.checking)
        recognize(spoken, print, seconds)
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
        request.contextualStrings = [rules.phrase] + rules.heardAs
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
                let wanted = ([phrase] + self.rules.heardAs).filter { !$0.isEmpty }
                let exact = guesses.first { guess in wanted.contains { " \(guess) ".contains(" \($0) ") } }
                var text = exact ?? Self.words(result.bestTranscription.formattedString)
                var match = exact != nil
                if !match, !self.rules.teaching, guesses.contains(where: { guess in
                    wanted.contains { Self.alike(guess, $0) >= 0.8 }
                }) { match = true }
                if self.rules.teaching {
                    if match { text = phrase }
                    if !match, let near = guesses.max(by: { Self.alike($0, phrase) < Self.alike($1, phrase) }),
                       Self.alike(near, phrase) >= 0.6, near.contains(" ") {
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
                self?.updateVoice()
                self?.locked()
            }
        }
        center.addObserver(forName: .init("com.apple.screenIsUnlocked"), object: nil, queue: .main) { [weak self] _ in
            MainActor.assumeIsolated {
                self?.isLocked = false
                self?.logUnlock()
                self?.unlocked()
                self?.updateVoice()
            }
        }
        NSWorkspace.shared.notificationCenter.addObserver(
            forName: NSWorkspace.screensDidWakeNotification, object: nil, queue: .main) { [weak self] _ in
            MainActor.assumeIsolated {
                self?.screenAsleep = false
                self?.updateVoice()
                self?.look()
            }
        }
        NSWorkspace.shared.notificationCenter.addObserver(
            forName: NSWorkspace.screensDidSleepNotification, object: nil, queue: .main) { [weak self] _ in
            MainActor.assumeIsolated {
                self?.screenAsleep = true
                self?.updateVoice()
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

    private func askForCamera(_ next: @escaping @MainActor @Sendable () -> Void) {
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
        return saved.isEmpty || (saved == "jarvis lock my mac" && !taught) ? "lock my mac" : saved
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
        for key in ["gesture2", "faces2", "voiceprints", "phraseSeconds", "heardAs", "gesture", "faces"] {
            UserDefaults.standard.removeObject(forKey: key)
        }
        SecItemDelete(Vault.query as CFDictionary)
        password = nil
        voiceSamples = []
        lesson = nil
        teaching = false
        keepVoice(false)
        clearActivity()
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
            if usual > 0 { rules.shortest = min(max(0.35, usual * 0.4), 0.8) }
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

    private func startCamera(wantImage: Bool, needHands: Bool, _ use: @escaping @MainActor (Seen) -> Void) {
        run += 1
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
        let field = NSSecureTextField(frame: NSRect(x: 0, y: 0, width: 240, height: 24))
        alert.accessoryView = field
        alert.addButton(withTitle: "Save")
        alert.addButton(withTitle: "Cancel")
        NSApp.activate(ignoringOtherApps: true)
        guard alert.runModal() == .alertFirstButtonReturn, !field.stringValue.isEmpty else { return }
        if Vault.save(field.stringValue) {
            password = field.stringValue
            status = "Password saved"
        }
    }

    func setAuto(_ on: Bool) {
        auto = on
        UserDefaults.standard.set(on, forKey: "auto")
        status = on ? "Ready" : "Face unlock is off"
    }

    func setEnabled(_ on: Bool) {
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
        if summoned { endSummon() }  // off until the shortcut is pressed again
        guard enabled else { return }
        attempts = 0
        typedAt = nil
        seenSoFar = Look()
        done()
        look()  // camera starts at once
        timer?.invalidate()
        // Keep trying for the first seconds; after a timeout, any key or touch starts the camera again
        timer = Timer.scheduledTimer(withTimeInterval: 0.5, repeats: true) { [weak self] _ in
            MainActor.assumeIsolated {
                guard let self else { return }
                if Date().timeIntervalSince(self.lockedAt) < 5 { return self.look() }
                if let any = CGEventType(rawValue: ~0),
                   CGEventSource.secondsSinceLastEventType(.hidSystemState, eventType: any) < 0.6 {
                    self.look()
                }
            }
        }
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
        DispatchQueue.main.asyncAfter(deadline: .now() + 30) { [weak self] in
            if self?.run == current { self?.stopCamera() }
        }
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
// A small pop-up that says what to click while macOS asks a question
nonisolated enum Hint: Sendable {
    case keychain, camera, microphone, speech, accessibility  // while macOS asks
    case speak         // after the shortcut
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
        }
    }

    var icon: String {
        switch self {
        case .login: return "exclamationmark.triangle.fill"
        case .ready: return "lightbulb.fill"
        case .speak: return "mic.fill"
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
        case .speak: return ["It turns off when your Mac locks. Press the shortcut again to cancel."]
        case .ready: return ["Say your phrase, with a short pause before and after it.",
                             "Talk normally, near your Mac. Music, TV or other people talking can hide your voice.",
                             "Prefer a shortcut? Open ConvenLock and choose it next to **Listen**. It uses the least battery."]
        }
    }
}

final class HintPanel {
    static let shared = HintPanel()
    private var panel: NSPanel?
    private var timer: Timer?

    // nil hides the hint
    nonisolated static func post(_ hint: Hint?) {
        DispatchQueue.main.async { MainActor.assumeIsolated { shared.show(hint) } }
    }

    static func close() { shared.show(nil) }

    private func show(_ hint: Hint?) {
        timer?.invalidate()
        timer = nil
        panel?.orderOut(nil)
        panel = nil
        guard let hint else {
            Monitor.shared.objectWillChange.send()  // a permission may have changed
            return
        }

        let view = NSHostingView(rootView: HintView(hint: hint))
        let p = NSPanel(contentRect: NSRect(origin: .zero, size: view.fittingSize),
                        styleMask: [.borderless, .nonactivatingPanel], backing: .buffered, defer: false)
        p.contentView = view
        p.isReleasedWhenClosed = false
        p.isOpaque = false
        p.backgroundColor = .clear
        p.hasShadow = true
        p.hidesOnDeactivate = false
        p.level = .floating
        p.collectionBehavior = [.canJoinAllSpaces, .fullScreenAuxiliary]
        if let area = NSScreen.main?.visibleFrame {
            p.setFrameOrigin(NSPoint(x: area.midX - p.frame.width / 2, y: area.minY + 40))
        }
        p.orderFrontRegardless()
        panel = p

        // macOS does not say when Accessibility is switched on, so check for up to three minutes
        guard hint == .accessibility else { return }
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
            Text("Use two or more everyday English words, like \u{201C}lock my mac\u{201D}. Avoid names and rare words like Jarvis or Omega. They are often heard wrong.")
                .foregroundStyle(.secondary)
        }
        .font(.callout)
        .fixedSize(horizontal: false, vertical: true)
    }
}

struct HintView: View {
    let hint: Hint

    var body: some View {
        HStack(alignment: .top, spacing: 14) {
            Image(systemName: hint.icon).font(.title).foregroundStyle(Color.accentColor)
            VStack(alignment: .leading, spacing: 8) {
                Text(hint.title).font(.title3.bold())
                ForEach(hint.steps.indices, id: \.self) { i in
                    Text(LocalizedStringKey((hint.steps.count > 1 ? "\(i + 1). " : "") + hint.steps[i]))
                        .font(.body).fixedSize(horizontal: false, vertical: true)
                }
            }
            Spacer(minLength: 0)
            Button { HintPanel.post(nil) } label: { Image(systemName: "xmark") }
                .buttonStyle(.plain).foregroundStyle(.secondary)
                .accessibilityLabel("Close hint")
        }
        .padding(18)
        .frame(width: 440)
        .background(Color(nsColor: .windowBackgroundColor), in: RoundedRectangle(cornerRadius: 14))
        .overlay(RoundedRectangle(cornerRadius: 14).stroke(Color.accentColor, lineWidth: 2))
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
            TextField("Lock phrase", text: $phrase, prompt: Text("lock my mac"))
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

struct MainView: View {
    @ObservedObject var m: Monitor
    @State private var phrase = Monitor.shared.phrase
    @State private var showTerms = false
    @State private var confirmErase = false
    @State private var confirmLogin = false
    @State private var showAll = false
    @State private var checked = Date()  // refreshes the permission list
    private let clock = Timer.publish(every: 2, tolerance: 1, on: .main, in: .common).autoconnect()

    var body: some View {
        Group {
            if m.guiding { GuideView(m: m).id(m.guiding) } else { main(checked) }
        }
        .frame(width: 460, height: 760)
        .onReceive(clock) { time in
            if NSApp.isActive { checked = time }
        }
        .onReceive(NotificationCenter.default.publisher(for: NSApplication.didBecomeActiveNotification)) { _ in
            checked = Date()
        }
        .sheet(isPresented: $showTerms) { TermsView() }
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
            Text("This removes your saved face, gesture, voice, password and activity from this Mac.")
        }
    }

    private func main(_ time: Date) -> some View {
        VStack(spacing: 0) {
            Form {
                badge
                missing(time)
                faceUnlock
                voiceLock
                options
                recent
            }
            .formStyle(.grouped)
            Divider()
            footer
        }
        .onChange(of: m.phrase) { phrase = m.phrase }
        .onAppear { phrase = m.phrase }
    }

    // Part of the list, so it scrolls away with everything else
    private var badge: some View {
        Section {
            VStack(spacing: 6) {
                Image(systemName: m.enabled ? "lock" : "lock.slash")
                    .font(.system(size: 38, weight: .light))
                Text("ConvenLock").font(.title2.bold())
                Text(m.status).foregroundStyle(.secondary).multilineTextAlignment(.center)
            }
            .frame(maxWidth: .infinity)
            .listRowBackground(Color.clear)
        }
    }

    @ViewBuilder private func missing(_ time: Date) -> some View {
        let needs = m.unfinished + m.needs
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

    private var faceUnlock: some View {
        Section("Face unlock") {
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
        }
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
        Section("Voice lock") {
            LabeledContent("Lock phrase") {
                // Left aligned in a visible box, so spaces show as you type them
                TextField("Lock phrase", text: $phrase, prompt: Text("lock my mac"))
                    .labelsHidden()
                    .textFieldStyle(.roundedBorder)
                    .multilineTextAlignment(.leading)
                    .frame(width: 200)
                    .onSubmit(savePhrase)
                Button("Save", action: savePhrase)
                    .disabled(PhraseListener.words(phrase) == m.phrase)
            }
            PhraseAdvice(phrase: phrase)
            LabeledContent("Your voice") {
                Text(m.voiceSamples.isEmpty ? "Not saved" : "Saved").foregroundStyle(.secondary)
                Button(m.voiceSamples.isEmpty ? "Teach…" : "Teach Again…") { m.teachVoice() }
            }
            Toggle("Lock when I say the phrase", isOn: Binding(
                get: { m.voice && !m.voiceSamples.isEmpty }, set: { m.setVoice($0) }))
            if m.voice && !m.voiceSamples.isEmpty {
                Picker("Listen", selection: Binding(
                    get: { m.alwaysListen },
                    set: { m.setAlwaysListen($0) })) {
                    Text("All the time").tag(true)
                    Text("After I press the shortcut").tag(false)
                }
                if m.alwaysListen {
                    Toggle("Pause voice lock on battery", isOn: Binding(
                        get: { m.pauseOnBattery }, set: { m.setPauseOnBattery($0) }))
                } else {
                    Picker("Shortcut", selection: Binding(
                        get: { m.shortcut }, set: { m.setShortcut($0) })) {
                        ForEach(Shortcut.choices, id: \.key) { Text($0.name).tag($0.key) }
                    }
                }
                tip(m.howToLock)
                if m.alwaysListen {
                    Label("Uses a little extra battery, because the microphone stays on. The shortcut uses the least.",
                          systemImage: "info.circle")
                        .font(.callout).foregroundStyle(.secondary).fixedSize(horizontal: false, vertical: true)
                } else {
                    tip("After the shortcut, the right words are enough, from any voice.")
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
        }
    }

    private var options: some View {
        Section("Options") {
            Toggle("Enable ConvenLock", isOn: Binding(
                get: { m.enabled }, set: { m.setEnabled($0) }))
            if !m.enabled { warning("Face unlock and voice lock do not work while this is off.") }
            Toggle("Launch at login", isOn: Binding(
                get: { m.atLogin }, set: { if $0 { m.setLogin(true) } else { confirmLogin = true } }))
            tip("Keep this on. After a restart, type your Mac password once. After that, your face and voice work by themselves.")
            LabeledContent("Lock this Mac") {
                Button("Lock Now") { m.lockMac() }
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
            VStack(spacing: 0) {
                Text("Made by").font(.caption).foregroundStyle(.secondary)
                Text("Manav Swarnkar").font(.title3.bold()).foregroundStyle(Color.accentColor)
            }
            .accessibilityElement(children: .combine)
            HStack {
                Button { showTerms = true } label: { Image(systemName: "questionmark") }
                    .buttonBorderShape(.circle)
                    .help("Terms and conditions")
                    .accessibilityLabel("Terms and conditions")
                Spacer()
                Button("Quit") { NSApp.terminate(nil) }
            }
        }
        .padding(.horizontal, 16)
        .padding(.vertical, 8)
    }
}

struct TermsView: View {
    @Environment(\.dismiss) private var dismiss

    private let terms: [(title: String, text: String)] = [
        ("Using ConvenLock", "By using ConvenLock you agree to these terms. If you do not agree, quit the app and move it to the Trash."),
        ("What it does", "ConvenLock locks your Mac when it hears your phrase, and unlocks it when it sees your face, with or without a hand gesture, as you choose. To unlock, it types the Mac password you saved."),
        ("Convenience, not strong security", "Face, gesture and voice checks can make mistakes. A photo, a video, a recording or a person who looks or sounds like you may fool them. Using your face alone is the weakest choice. Do not rely on ConvenLock to protect sensitive information. Keep your password and Touch ID as a backup."),
        ("Your responsibility", "Use ConvenLock only on a Mac you own or are allowed to manage, and record only your own face and voice, or those of someone who has agreed. Check your employer's or school's rules before using it on their Mac."),
        ("Your data", "Everything stays on this Mac. Your password is kept in the macOS Keychain. Your face, gesture and voice are stored as numbers in the app's settings, and the activity list keeps the last 30 events. ConvenLock sends nothing to its developer. You can delete it all with Erase in the app."),
        ("Camera and microphone", "The camera runs while you record and for short periods while the Mac is locked. The microphone runs while you teach your phrase, and while voice lock is on, the Mac is unlocked and its screen is awake. Only sounds that match your voice are turned into words, on this Mac. If you choose the shortcut instead, the microphone runs only from the shortcut until the Mac locks or you press it again, and what is said in that time is turned into words, whoever says it. Recordings are not saved."),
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
        NSApp.setActivationPolicy(.regular)  // the Dock shows a dot for as long as the app runs
        // Stay quiet when macOS starts the app at login
        let event = NSAppleEventManager.shared().currentAppleEvent
        let atLogin = event?.paramDescriptor(forKeyword: AEKeyword(keyAEPropData))?.enumCodeValue
            == OSType(keyAELaunchedAsLogInItem)
        if !atLogin { showWindow() }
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

    func showWindow() {
        if window == nil {
            let w = NSWindow(contentRect: NSRect(x: 0, y: 0, width: 460, height: 760),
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

@main
struct ConvenLockApp: App {
    @NSApplicationDelegateAdaptor(AppDelegate.self) private var delegate
    @ObservedObject private var monitor = Monitor.shared

    var body: some Scene {
        MenuBarExtra("ConvenLock", systemImage: !monitor.enabled ? "lock.slash"
                     : monitor.needs.isEmpty ? "lock" : "lock.trianglebadge.exclamationmark") {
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
