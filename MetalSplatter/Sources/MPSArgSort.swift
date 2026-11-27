//  Original source: https://gist.github.com/kemchenj/26e1dad40e5b89de2828bad36c81302f
//  Assessed Feb 2, 2025.
import MetalPerformanceShaders
import MetalPerformanceShadersGraph

public class MPSArgSort {
    private let dataType: MPSDataType
    private let graph: MPSGraph
    private let graphExecutable: MPSGraphExecutable
    private let inputTensor: MPSGraphTensor
    private let outputTensor: MPSGraphTensor

    init(dataType: MPSDataType, descending: Bool = false) {
        self.dataType = dataType

        let graph = MPSGraph()
        let inputTensor = graph.placeholder(shape: nil, dataType: dataType, name: nil)
        let outputTensor = graph.argSort(inputTensor, axis: 0, descending: descending, name: nil)

        self.graph = graph
        self.inputTensor = inputTensor
        self.outputTensor = outputTensor
        self.graphExecutable = autoreleasepool {
            let compilationDescriptor = MPSGraphCompilationDescriptor()
            compilationDescriptor.waitForCompilationCompletion = true
            compilationDescriptor.disableTypeInference()
            return graph.compile(with: nil,
                                 feeds: [inputTensor : MPSGraphShapedType(shape: nil, dataType: dataType)],
                                 targetTensors: [outputTensor],
                                 targetOperations: nil,
                                 compilationDescriptor: compilationDescriptor)
        }
    }

    enum SortError: Error {
        case failedToCreateCommandBuffer
        case commandBufferFailed(Error?)
    }

    func callAsFunction(
        commandQueue: any MTLCommandQueue,
        input: any MTLBuffer,
        output: any MTLBuffer,
        count: Int
    ) throws {
        guard count > 0 else { return }
        try autoreleasepool {
            guard let commandBuffer = commandQueue.makeCommandBuffer() else {
                throw SortError.failedToCreateCommandBuffer
            }
            encodeImpl(commandBuffer: commandBuffer,
                       input: input,
                       output: output,
                       count: count,
                       waitUntilCompleted: false)
            commandBuffer.commit()
            commandBuffer.waitUntilCompleted()
            if commandBuffer.status != .completed {
                throw SortError.commandBufferFailed(commandBuffer.error)
            }
        }
    }

    func encode(
        commandBuffer: any MTLCommandBuffer,
        input: any MTLBuffer,
        output: any MTLBuffer,
        count: Int
    ) {
        guard count > 0 else { return }
        encodeImpl(commandBuffer: commandBuffer,
                   input: input,
                   output: output,
                   count: count,
                   waitUntilCompleted: false)
    }

    private func encodeImpl(
        commandBuffer: any MTLCommandBuffer,
        input: any MTLBuffer,
        output: any MTLBuffer,
        count: Int,
        waitUntilCompleted: Bool
    ) {
        let shape: [NSNumber] = [count as NSNumber]
        let inputData = MPSGraphTensorData(input, shape: shape, dataType: dataType)
        let outputData = MPSGraphTensorData(output, shape: shape, dataType: .int32)
        let executionDescriptor = MPSGraphExecutableExecutionDescriptor()
        executionDescriptor.waitUntilCompleted = waitUntilCompleted
        graphExecutable.encode(to: MPSCommandBuffer(commandBuffer: commandBuffer),
                               inputs: [inputData],
                               results: [outputData],
                               executionDescriptor: executionDescriptor)
    }
}
