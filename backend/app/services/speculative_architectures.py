"""Target architectures that each engine release can draft for.

Read from the model classes in the source of the release, not from its feature
list. Left out: draft models, embedding models and wrappers. The steps to add a
release are in docs/advanced-features/speculative-compatibility.md."""

# Classes with `SupportsEagle3` whose model type contains "llama" or "qwen":
# `SpeculativeConfig` refuses every other type.
VLLM_0_10_2_EAGLE3 = frozenset(
    """
    Fairseq2LlamaForCausalLM LLaMAForCausalLM Llama4ForCausalLM LlamaForCausalLM
    Qwen2ForCausalLM Qwen3ForCausalLM
    """.split()
)

# Classes with `SupportsEagle3`, directly or inherited.
VLLM_0_36_0_EAGLE3 = frozenset(
    """
    AXK1ForCausalLM AfmoeForCausalLM ApertusForCausalLM ArceeForCausalLM
    AriaForConditionalGeneration BeamForCausalLM Cohere2MoeForCausalLM
    CohereCompassForConditionalGeneration Cosmos3ForConditionalGeneration CwmForCausalLM
    DeepseekForCausalLM DeepseekV2ForCausalLM DeepseekV32ForCausalLM DeepseekV3ForCausalLM
    DeepseekV41ForCausalLM DeepseekV4ForCausalLM DeepseekV4ForConditionalGeneration
    Emu3ForConditionalGeneration ErgoForCausalLM Ernie4_5ForCausalLM
    Exaone4_5_ForConditionalGeneration ExaoneForCausalLM FlexOlmoForCausalLM
    GPTBigCodeForCausalLM GPTJForCausalLM GPTNeoXForCausalLM Gemma4ForCausalLM
    Gemma4ForConditionalGeneration Gemma4UnifiedForConditionalGeneration GemmaForCausalLM
    Glm5NextForCausalLM Glm5NextForConditionalGeneration GlmForCausalLM GlmMoeDsaForCausalLM
    GptOssForCausalLM GraniteDoclingForConditionalGeneration GraniteForCausalLM
    GraniteMoeForCausalLM GraniteMoeSWAForCausalLM GraniteMoeSharedForCausalLM
    GraniteSWAForCausalLM HunYuanDenseV1ForCausalLM HunYuanMoEV1ForCausalLM
    HunYuanVLForConditionalGeneration IQuestCoderForCausalLM Inkling2ForConditionalGeneration
    Inkling2LoopForConditionalGeneration InternLM3ForCausalLM
    InternS1ProForConditionalGeneration InternS2MobiusForConditionalGeneration
    InternS2PreviewForConditionalGeneration Jais2ForCausalLM K2HorizonForCausalLM
    KimiK25ForConditionalGeneration KimiK31ForConditionalGeneration
    KimiK3ForConditionalGeneration KimiLinearForCausalLM Kolibri1ForCausalLM LagunaForCausalLM
    Lfm3ForCausalLM LightOnOCRForConditionalGeneration Llama4ForCausalLM
    Llama4ForConditionalGeneration LlamaForCausalLM LlavaForConditionalGeneration
    MellumForCausalLM MiMoForCausalLM MiMoV2FlashForCausalLM MiMoV2ForCausalLM
    MiMoV2OmniForCausalLM MiniCPM3ForCausalLM MiniCPM5MoEForCausalLM MiniCPMForCausalLM
    MiniCPMOcrForConditionalGeneration MiniCPMV4_6ForConditionalGeneration
    MiniCPMV4_7ForConditionalGeneration MiniMaxM2ForCausalLM MiniMaxM3SparseForCausalLM
    MiniMaxM3SparseForConditionalGeneration Ministral3ForCausalLM
    Mistral3ForConditionalGeneration MistralForCausalLM MistralLarge3ForCausalLM
    MistralLarge4ForCausalLM ModernBertDecoderForCausalLM MuseGlimmerForCausalLM
    MuseGlimmerForConditionalGeneration MuseSparkForConditionalGeneration NanbeigeForCausalLM
    Nemotron3_5TranscribeForConditionalGeneration NemotronHForCausalLM
    NemotronHPuzzleForCausalLM Olmo2ForCausalLM Olmo3ForCausalLM OlmoForCausalLM
    OlmoeForCausalLM OmniASRForConditionalGeneration OpenCUAForConditionalGeneration
    Param2MoEForCausalLM Phi3ForCausalLM PhiForCausalLM PixtralForConditionalGeneration
    Plamo3ForCausalLM Qwen2ForCausalLM Qwen2MoeForCausalLM Qwen2_5_VLForConditionalGeneration
    Qwen3ASRForConditionalGeneration Qwen3ForCausalLM Qwen3MoeForCausalLM Qwen3NextForCausalLM
    Qwen3OmniMoeThinkerForConditionalGeneration Qwen3VLForConditionalGeneration
    Qwen3VLMoeForConditionalGeneration Qwen3_5ForCausalLM Qwen3_5ForConditionalGeneration
    Qwen3_5MoeForCausalLM Qwen3_5MoeForConditionalGeneration Qwen4ExpForConditionalGeneration
    Qwen4MoeForConditionalGeneration RicursiveForCausalLM SarvamMLAForCausalLM
    SarvamMoEForCausalLM SeedOssForCausalLM SmolLM3ForCausalLM StableLmForCausalLM
    Starcoder2ForCausalLM Step1ForCausalLM UnlimitedOCR2TextForCausalLM VaultGemmaForCausalLM
    VibeVoiceAsrForConditionalGeneration YoutuForCausalLM
    """.split()
)

# Classes with `get_embed_and_head`, which the EAGLE worker calls at startup.
SGLANG_0_5_5_EAGLE = frozenset(
    """
    ApertusForCausalLM BailingMoEForCausalLM BailingMoeForCausalLM BailingMoeV2ForCausalLM
    DeepseekV2ForCausalLM DeepseekV32ForCausalLM DeepseekV3ForCausalLM DotsOCRForCausalLM
    Ernie4_5_ForCausalLM Ernie4_5_MoeForCausalLM FalconH1ForCausalLM Glm4ForCausalLM
    Glm4MoeForCausalLM Glm4vForConditionalGeneration Glm4vMoeForConditionalGeneration
    GptOssForCausalLM InternLM3ForCausalLM Llama4ForCausalLM Llama4ForConditionalGeneration
    LlamaForCausalLM LongcatFlashForCausalLM MiMoForCausalLM MistralForCausalLM OPTForCausalLM
    Phi3ForCausalLM Qwen2ForCausalLM Qwen2_5_VLForConditionalGeneration Qwen3ForCausalLM
    Qwen3MoeForCausalLM Qwen3NextForCausalLM
    """.split()
)

# As above, and with `set_eagle3_layers_to_capture`.
SGLANG_0_5_5_EAGLE3 = frozenset(
    """
    ApertusForCausalLM DeepseekV2ForCausalLM DeepseekV32ForCausalLM DeepseekV3ForCausalLM
    Glm4MoeForCausalLM GptOssForCausalLM InternLM3ForCausalLM Llama4ForCausalLM
    Llama4ForConditionalGeneration LlamaForCausalLM MistralForCausalLM Phi3ForCausalLM
    Qwen2ForCausalLM Qwen2_5_VLForConditionalGeneration Qwen3ForCausalLM Qwen3MoeForCausalLM
    """.split()
)

# Classes with `get_embed_and_head`.
SGLANG_1_0_1_EAGLE = frozenset(
    """
    ApertusForCausalLM BailingMoEForCausalLM BailingMoELinearForCausalLM BailingMoeForCausalLM
    BailingMoeV2ForCausalLM BailingMoeV2_5ForCausalLM BailingMoeV3ForCausalLM
    BailingMoeV3VLForConditionalGeneration Cosmos3ForConditionalGeneration DeepseekV2ForCausalLM
    DeepseekV32ForCausalLM DeepseekV3ForCausalLM DeepseekV4ForCausalLM
    Dots3LanguageModelForCausalLM Dots3NoteForCausalLM DotsNoteOmniForConditionalGeneration
    DotsOCRForCausalLM Ernie4_5_ForCausalLM Ernie4_5_MoeForCausalLM Ernie5_5_MoeForCausalLM
    Exaone4ForCausalLM ExaoneMoEForCausalLM ExaoneMoeForCausalLM FalconH1ForCausalLM
    FlintForCausalLM Gemma3ForCausalLM Gemma3ForConditionalGeneration Gemma4ForCausalLM
    Gemma4ForConditionalGeneration Gemma4UnifiedForConditionalGeneration GigaChat35ForCausalLM
    GigaChat4ForCausalLM Glm4ForCausalLM Glm4MoeForCausalLM Glm4MoeLiteForCausalLM
    Glm4vForConditionalGeneration Glm4vMoeForConditionalGeneration
    Glm5NextForConditionalGeneration GlmMoeDsaForCausalLM GlmOcrForConditionalGeneration
    GptOssForCausalLM HYV3ForCausalLM HYV4FlashForConditionalGeneration HYV4ForCausalLM
    IQuestCoderForCausalLM IQuestQ1ForCausalLM InklingForConditionalGeneration
    InternLM3ForCausalLM InternS1ProForConditionalGeneration InternS2MobiusForCausalLM
    InternS2MobiusForConditionalGeneration InternS2PreviewForConditionalGeneration
    KimiK25ForConditionalGeneration LagunaForCausalLM LightOnOCRForConditionalGeneration
    Llama4ForCausalLM Llama4ForConditionalGeneration LlamaForCausalLM LlavaBaseForCausalLM
    LlavaForConditionalGeneration LlavaLlamaForCausalLM LlavaMistralForCausalLM
    LlavaQwenForCausalLM LongcatFlashForCausalLM MellumForCausalLM MiMoForCausalLM
    MiMoV2ASRForCausalLM MiMoV2FlashForCausalLM MiMoV2ForCausalLM MindSporeForCausalLM
    MiniCPM5ForCausalLM MiniMaxM2ForCausalLM MiniMaxM3SparseForCausalLM
    MiniMaxM3SparseForConditionalGeneration Ministral3ForCausalLM
    Mistral3ForConditionalGeneration MistralForCausalLM MistralLarge3ForCausalLM
    MistralLarge4ForCausalLM NanbeigeForCausalLM Nemotron4ForConditionalGeneration
    NemotronHForCausalLM NemotronHPuzzleForCausalLM NemotronShortcutForConditionalGeneration
    OPTForCausalLM PaddleOCRVLForConditionalGeneration Phi3ForCausalLM
    PixtralForConditionalGeneration Qwen2ForCausalLM Qwen2MoeForCausalLM
    Qwen2_5_VLForConditionalGeneration Qwen3ForCausalLM Qwen3MoeForCausalLM Qwen3NextForCausalLM
    Qwen3OmniMoeThinkerForConditionalGeneration Qwen3VLForConditionalGeneration
    Qwen3VLMoeForConditionalGeneration Qwen3_5ForCausalLM Qwen3_5ForConditionalGeneration
    Qwen3_5MoeForCausalLM Qwen3_5MoeForConditionalGeneration Qwen4ExpForConditionalGeneration
    SarvamMoEForCausalLM Spark2_5ForCausalLM Step3p5ForCausalLM Step3p7ForConditionalGeneration
    Step5ForCausalLM Step5ForConditionalGeneration TeleFLMForCausalLM Xing4_0ForCausalLM
    YiVLForCausalLM
    """.split()
)

# As above, and with `set_eagle3_layers_to_capture`.
SGLANG_1_0_1_EAGLE3 = frozenset(
    """
    ApertusForCausalLM BailingMoEForCausalLM BailingMoeForCausalLM BailingMoeV2ForCausalLM
    Cosmos3ForConditionalGeneration DeepseekV2ForCausalLM DeepseekV32ForCausalLM
    DeepseekV3ForCausalLM ExaoneMoEForCausalLM ExaoneMoeForCausalLM FlintForCausalLM
    Gemma3ForCausalLM Gemma3ForConditionalGeneration Gemma4ForCausalLM
    Gemma4ForConditionalGeneration Gemma4UnifiedForConditionalGeneration Glm4MoeForCausalLM
    Glm4MoeLiteForCausalLM Glm5NextForConditionalGeneration GlmMoeDsaForCausalLM
    GptOssForCausalLM IQuestCoderForCausalLM InternLM3ForCausalLM
    InternS1ProForConditionalGeneration InternS2MobiusForCausalLM
    InternS2MobiusForConditionalGeneration InternS2PreviewForConditionalGeneration
    KimiK25ForConditionalGeneration Llama4ForCausalLM Llama4ForConditionalGeneration
    LlamaForCausalLM LongcatFlashForCausalLM MellumForCausalLM MindSporeForCausalLM
    MiniCPM5ForCausalLM MiniMaxM2ForCausalLM MiniMaxM3SparseForCausalLM
    MiniMaxM3SparseForConditionalGeneration Ministral3ForCausalLM MistralForCausalLM
    MistralLarge3ForCausalLM MistralLarge4ForCausalLM Phi3ForCausalLM Qwen2ForCausalLM
    Qwen2MoeForCausalLM Qwen2_5_VLForConditionalGeneration Qwen3ForCausalLM Qwen3MoeForCausalLM
    Qwen3NextForCausalLM Qwen3OmniMoeThinkerForConditionalGeneration
    Qwen3VLForConditionalGeneration Qwen3VLMoeForConditionalGeneration Qwen3_5ForCausalLM
    Qwen3_5ForConditionalGeneration Qwen3_5MoeForCausalLM Qwen3_5MoeForConditionalGeneration
    Qwen4ExpForConditionalGeneration SarvamMoEForCausalLM TeleFLMForCausalLM
    """.split()
)
