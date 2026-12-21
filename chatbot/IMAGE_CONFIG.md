# TinyLLM Chatbot Image Generation Configuration Examples

## SwarmUI Configuration (Default)

```bash
# Use SwarmUI for image generation (default)
export IMAGE_PROVIDER="swarmui"
export SWARMUI="http://localhost:7801"
export IMAGE_MODEL="OfficialStableDiffusion/sd_xl_base_1.0"
export IMAGE_WIDTH=1024
export IMAGE_HEIGHT=1024
export IMAGE_CFGSCALE=7.5
export IMAGE_STEPS=20
export IMAGE_SEED=-1
export IMAGE_TIMEOUT=300
```

## OpenAI Configuration

```bash
# Use OpenAI for image generation
export IMAGE_PROVIDER="openai"
export OPENAI_API_KEY="your-openai-api-key-here"
export OPENAI_API_BASE="https://api.openai.com/v1"  # Optional, defaults to OpenAI
export OPENAI_IMAGE_MODEL="gpt-image-2.6-flare"  # or "gpt-image-2.6-sunburst" for fine detail
export OPENAI_IMAGE_SIZE="1024x1024"    # See valid sizes below
export OPENAI_IMAGE_QUALITY="auto"      # or "low", "medium", "high", "xhigh", "max"
export IMAGE_TIMEOUT=300
```

## Valid Image Sizes

### GPT image models
- 1024x1024 (square)
- 1536x1024 (landscape)
- 1024x1536 (portrait)
- auto (the model picks)
- A custom WIDTHxHEIGHT such as 1536x864: both edges multiples of 16 and at most 3840 px, aspect ratio between 1:3 and 3:1, and 655,360 to 8,294,400 pixels in total

Any other size falls back to 1024x1024. DALL-E 2 and DALL-E 3 were shut down on 12 May 2026 (see OpenAI's [deprecations page](https://developers.openai.com/api/docs/deprecations)).

## Docker Compose Example

```yaml
version: '3.8'
services:
  chatbot-swarmui:
    image: jasonacox/chatbot:latest
    ports:
      - "5000:5000"
    environment:
      - IMAGE_PROVIDER=swarmui
      - SWARMUI=http://swarmui:7801
      - IMAGE_MODEL=OfficialStableDiffusion/sd_xl_base_1.0
    depends_on:
      - swarmui

  chatbot-openai:
    image: jasonacox/chatbot:latest
    ports:
      - "5001:5000"
    environment:
      - IMAGE_PROVIDER=openai
      - OPENAI_API_KEY=${OPENAI_API_KEY}
      - OPENAI_IMAGE_MODEL=gpt-image-2.6-flare
      - OPENAI_IMAGE_SIZE=1024x1024
      - OPENAI_IMAGE_QUALITY=high
```

## Switching Between Providers

You can switch between providers by changing the `IMAGE_PROVIDER` environment variable:

- Set to `"swarmui"` for local SwarmUI image generation
- Set to `"openai"` for OpenAI image generation (GPT image models)

The chatbot will automatically use the appropriate configuration and test the connection on startup.

## Notes

- OpenAI image generation requires a valid API key and may incur costs
- `OPENAI_IMAGE_STYLE` and the `standard`/`hd` qualities were DALL-E only. GPT image models take no style (describe it in the prompt), and a `standard` or `hd` setting falls back to `auto`
- SwarmUI requires a local installation and GPU resources
- The chatbot will gracefully fall back to text-only mode if image generation is unavailable
- You can check the current image provider status at `/stats` endpoint
