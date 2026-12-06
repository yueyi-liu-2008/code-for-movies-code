import Foundation
import Vision
import ImageIO
import CoreVideo

// Input images are private work copies. Each output is one soft instance matte in that folder.
@available(macOS 14.0, *)
func masks(_ path: String) throws {
    let url = URL(fileURLWithPath: path)
    guard let source = CGImageSourceCreateWithURL(url as CFURL, nil),
          let image = CGImageSourceCreateImageAtIndex(source, 0, nil) else { return }
    let handler = VNImageRequestHandler(cgImage: image)
    let request = VNGenerateForegroundInstanceMaskRequest()
    try handler.perform([request])
    guard let observation = request.results?.first else { return }
    for instance in observation.allInstances {
        let matte = try observation.generateScaledMaskForImage(forInstances: IndexSet(integer: instance), from: handler)
        CVPixelBufferLockBaseAddress(matte, .readOnly)
        defer { CVPixelBufferUnlockBaseAddress(matte, .readOnly) }
        let w = CVPixelBufferGetWidth(matte), h = CVPixelBufferGetHeight(matte)
        let stride = CVPixelBufferGetBytesPerRow(matte)
        let base = CVPixelBufferGetBaseAddress(matte)!
        let floating = CVPixelBufferGetPixelFormatType(matte) == kCVPixelFormatType_OneComponent32Float
        var pixels = [UInt8](repeating: 0, count: w*h)
        for y in 0..<h {
            for x in 0..<w {
                if floating {
                    let alpha = base.assumingMemoryBound(to: Float.self)[y*stride/4+x]
                    pixels[y*w+x] = UInt8(max(0, min(255, (alpha*255).rounded())))
                } else {
                    pixels[y*w+x] = base.assumingMemoryBound(to: UInt8.self)[y*stride+x]
                }
            }
        }
        let dest = url.deletingPathExtension().appendingPathExtension("instance-\(instance).pgm")
        try (Data("P5\n\(w) \(h)\n255\n".utf8) + Data(pixels)).write(to: dest, options: .atomic)
    }
}
if #available(macOS 14.0, *) {
    for input in CommandLine.arguments.dropFirst() { try masks(input) }
}
