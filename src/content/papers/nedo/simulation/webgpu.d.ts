// Minimal WebGPU ambient types for TypeScript strict mode when @webgpu/types is not installed.

interface Navigator {
    readonly gpu?: GPU;
}

interface GPU {
    requestAdapter(
        options?: GPURequestAdapterOptions,
    ): Promise<GPUAdapter | null>;
    getPreferredCanvasFormat(): GPUTextureFormat;
}

interface GPURequestAdapterOptions {
    powerPreference?: "low-power" | "high-performance";
    forceFallbackAdapter?: boolean;
}

interface GPUAdapter {
    readonly features: ReadonlySet<string>;
    readonly limits: GPUSupportedLimits;
    readonly info?: GPUAdapterInfo;
    requestDevice(descriptor?: GPUDeviceDescriptor): Promise<GPUDevice>;
}

interface GPUAdapterInfo {
    readonly vendor?: string;
    readonly architecture?: string;
    readonly device?: string;
    readonly description?: string;
}

interface GPUSupportedLimits {
    readonly maxStorageBufferBindingSize: number;
    readonly maxBufferSize: number;
    readonly maxComputeWorkgroupStorageSize: number;
    readonly maxComputeInvocationsPerWorkgroup: number;
    readonly maxComputeWorkgroupsPerDimension: number;
    readonly maxStorageBuffersPerShaderStage: number;
}

interface GPUDeviceDescriptor {
    label?: string;
    requiredFeatures?: string[];
    requiredLimits?: Record<string, number>;
}

interface GPUDevice {
    readonly features: ReadonlySet<string>;
    readonly limits: GPUSupportedLimits;
    readonly queue: GPUQueue;
    readonly lost: Promise<GPUDeviceLostInfo>;
    destroy(): void;
    createBuffer(descriptor: GPUBufferDescriptor): GPUBuffer;
    createTexture(descriptor: GPUTextureDescriptor): GPUTexture;
    createShaderModule(descriptor: GPUShaderModuleDescriptor): GPUShaderModule;
    createBindGroupLayout(
        descriptor: GPUBindGroupLayoutDescriptor,
    ): GPUBindGroupLayout;
    createPipelineLayout(
        descriptor: GPUPipelineLayoutDescriptor,
    ): GPUPipelineLayout;
    createBindGroup(descriptor: GPUBindGroupDescriptor): GPUBindGroup;
    createComputePipeline(
        descriptor: GPUComputePipelineDescriptor,
    ): GPUComputePipeline;
    createComputePipelineAsync(
        descriptor: GPUComputePipelineDescriptor,
    ): Promise<GPUComputePipeline>;
    createRenderPipeline(
        descriptor: GPURenderPipelineDescriptor,
    ): GPURenderPipeline;
    createRenderPipelineAsync(
        descriptor: GPURenderPipelineDescriptor,
    ): Promise<GPURenderPipeline>;
    createSampler(descriptor?: {
        compare?: string;
        magFilter?: string;
        minFilter?: string;
    }): GPUSampler;
    createCommandEncoder(descriptor?: { label?: string }): GPUCommandEncoder;
    pushErrorScope(filter: "validation" | "out-of-memory" | "internal"): void;
    popErrorScope(): Promise<{ message: string } | null>;
    addEventListener(
        type: "uncapturederror",
        listener: (event: { error?: { message?: string } }) => void,
    ): void;
}

interface GPUDeviceLostInfo {
    readonly reason: string;
    readonly message: string;
}

interface GPUQueue {
    submit(commandBuffers: Iterable<GPUCommandBuffer>): void;
    onSubmittedWorkDone(): Promise<void>;
    writeBuffer(
        buffer: GPUBuffer,
        bufferOffset: number,
        data: ArrayBufferView | ArrayBuffer,
        dataOffset?: number,
        size?: number,
    ): void;
}

interface GPUBufferDescriptor {
    label?: string;
    size: number;
    usage: number;
    mappedAtCreation?: boolean;
}

interface GPUBuffer {
    readonly size: number;
    readonly usage: number;
    readonly mapState: "unmapped" | "pending" | "mapped";
    mapAsync(mode: number, offset?: number, size?: number): Promise<void>;
    getMappedRange(offset?: number, size?: number): ArrayBuffer;
    unmap(): void;
    destroy(): void;
}

type GPUTextureFormat =
    | "bgra8unorm"
    | "rgba8unorm"
    | "rgba16float"
    | "depth24plus"
    | "depth32float"
    | string;

interface GPUTextureDescriptor {
    label?: string;
    size:
        | [number, number, number?]
        | { width: number; height: number; depthOrArrayLayers?: number };
    sampleCount?: number;
    format: GPUTextureFormat;
    usage: number;
}

interface GPUTexture {
    createView(descriptor?: Record<string, unknown>): GPUTextureView;
    destroy(): void;
}

interface GPUTextureView {}
interface GPUSampler {}

interface GPUCanvasContext {
    configure(configuration: GPUCanvasConfiguration): void;
    unconfigure(): void;
    getCurrentTexture(): GPUTexture;
}

interface GPUCanvasConfiguration {
    device: GPUDevice;
    format: GPUTextureFormat;
    alphaMode?: "opaque" | "premultiplied";
    usage?: number;
}

interface HTMLCanvasElement {
    getContext(contextId: "webgpu"): GPUCanvasContext | null;
}

interface GPUShaderModuleDescriptor {
    label?: string;
    code: string;
}

interface GPUShaderModule {
    getCompilationInfo?(): Promise<{
        messages: Array<{
            type: string;
            message: string;
            lineNum: number;
            linePos: number;
        }>;
    }>;
}

interface GPUBindGroupLayout {}
interface GPUPipelineLayout {}
interface GPUBindGroup {}

interface GPUBindGroupLayoutDescriptor {
    label?: string;
    entries: Array<{
        binding: number;
        visibility: number;
        buffer?: {
            type?: "uniform" | "storage" | "read-only-storage";
            hasDynamicOffset?: boolean;
            minBindingSize?: number;
        };
    }>;
}

interface GPUPipelineLayoutDescriptor {
    label?: string;
    bindGroupLayouts: GPUBindGroupLayout[];
}

interface GPUBindGroupDescriptor {
    label?: string;
    layout: GPUBindGroupLayout;
    entries: Array<{
        binding: number;
        resource:
            | { buffer: GPUBuffer; offset?: number; size?: number }
            | GPUTextureView
            | GPUSampler;
    }>;
}

interface GPUComputePipelineDescriptor {
    label?: string;
    layout: GPUPipelineLayout | "auto";
    compute: {
        module: GPUShaderModule;
        entryPoint: string;
        constants?: Record<string, number>;
    };
}

interface GPUComputePipeline {
    getBindGroupLayout(index: number): GPUBindGroupLayout;
}

interface GPURenderPipelineDescriptor {
    label?: string;
    layout: GPUPipelineLayout | "auto";
    vertex: {
        module: GPUShaderModule;
        entryPoint: string;
        buffers?: Array<{
            arrayStride: number;
            stepMode?: "vertex" | "instance";
            attributes: Array<{
                format: string;
                offset: number;
                shaderLocation: number;
            }>;
        }>;
    };
    fragment?: {
        module: GPUShaderModule;
        entryPoint: string;
        targets: Array<{
            format: GPUTextureFormat;
            blend?: {
                color: {
                    srcFactor: string;
                    dstFactor: string;
                    operation?: string;
                };
                alpha: {
                    srcFactor: string;
                    dstFactor: string;
                    operation?: string;
                };
            };
            writeMask?: number;
        }>;
    };
    primitive?: {
        topology?: "triangle-list" | "line-list" | "triangle-strip";
        cullMode?: "none" | "front" | "back";
        frontFace?: "ccw" | "cw";
    };
    depthStencil?: {
        format: GPUTextureFormat;
        depthWriteEnabled: boolean;
        depthCompare: "less" | "less-equal" | "always" | "greater";
        depthBias?: number;
        depthBiasSlopeScale?: number;
    };
    multisample?: {
        count?: number;
    };
}

interface GPURenderPipeline {
    getBindGroupLayout(index: number): GPUBindGroupLayout;
}

interface GPUCommandBuffer {}

interface GPUCommandEncoder {
    beginComputePass(descriptor?: { label?: string }): GPUComputePassEncoder;
    beginRenderPass(descriptor: GPURenderPassDescriptor): GPURenderPassEncoder;
    copyBufferToBuffer(
        source: GPUBuffer,
        sourceOffset: number,
        destination: GPUBuffer,
        destinationOffset: number,
        size: number,
    ): void;
    clearBuffer(buffer: GPUBuffer, offset?: number, size?: number): void;
    finish(): GPUCommandBuffer;
}

interface GPUComputePassEncoder {
    setPipeline(pipeline: GPUComputePipeline): void;
    setBindGroup(index: number, bindGroup: GPUBindGroup): void;
    dispatchWorkgroups(x: number, y?: number, z?: number): void;
    dispatchWorkgroupsIndirect(
        indirectBuffer: GPUBuffer,
        indirectOffset: number,
    ): void;
    end(): void;
}

interface GPURenderPassDescriptor {
    label?: string;
    colorAttachments: Array<{
        view: GPUTextureView;
        resolveTarget?: GPUTextureView;
        clearValue?: { r: number; g: number; b: number; a: number };
        loadOp: "clear" | "load";
        storeOp: "store" | "discard";
    }>;
    depthStencilAttachment?: {
        view: GPUTextureView;
        depthClearValue?: number;
        depthLoadOp: "clear" | "load";
        depthStoreOp: "store" | "discard";
    };
}

interface GPURenderPassEncoder {
    setPipeline(pipeline: GPURenderPipeline): void;
    setBindGroup(index: number, bindGroup: GPUBindGroup): void;
    setVertexBuffer(
        slot: number,
        buffer: GPUBuffer,
        offset?: number,
        size?: number,
    ): void;
    setIndexBuffer(
        buffer: GPUBuffer,
        indexFormat: "uint16" | "uint32",
        offset?: number,
        size?: number,
    ): void;
    draw(
        vertexCount: number,
        instanceCount?: number,
        firstVertex?: number,
        firstInstance?: number,
    ): void;
    drawIndexed(
        indexCount: number,
        instanceCount?: number,
        firstIndex?: number,
        baseVertex?: number,
        firstInstance?: number,
    ): void;
    end(): void;
}

declare var GPUBufferUsage: {
    readonly MAP_READ: number;
    readonly MAP_WRITE: number;
    readonly COPY_SRC: number;
    readonly COPY_DST: number;
    readonly INDEX: number;
    readonly VERTEX: number;
    readonly UNIFORM: number;
    readonly STORAGE: number;
    readonly INDIRECT: number;
    readonly QUERY_RESOLVE: number;
};

declare var GPUTextureUsage: {
    readonly COPY_SRC: number;
    readonly COPY_DST: number;
    readonly TEXTURE_BINDING: number;
    readonly STORAGE_BINDING: number;
    readonly RENDER_ATTACHMENT: number;
};

declare var GPUShaderStage: {
    readonly VERTEX: number;
    readonly FRAGMENT: number;
    readonly COMPUTE: number;
};

declare var GPUMapMode: {
    readonly READ: number;
    readonly WRITE: number;
};
