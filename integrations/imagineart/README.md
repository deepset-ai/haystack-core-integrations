# imagineart-haystack

[![PyPI - Version](https://img.shields.io/pypi/v/imagineart-haystack.svg)](https://pypi.org/project/imagineart-haystack)
[![PyPI - Python Version](https://img.shields.io/pypi/pyversions/imagineart-haystack.svg)](https://pypi.org/project/imagineart-haystack)

- [Integration page](https://haystack.deepset.ai/integrations/imagineart)
- [Changelog](https://github.com/deepset-ai/haystack-core-integrations/blob/main/integrations/imagineart/CHANGELOG.md)

---

## Contributing

Refer to the general [Contribution Guidelines](https://github.com/deepset-ai/haystack-core-integrations/blob/main/CONTRIBUTING.md).

## Usage

Set `IMAGINE_API_KEY` to your ImagineArt API key, then:

```python
from haystack_integrations.components.generators.imagineart import ImagineArtImageGenerator

generator = ImagineArtImageGenerator()
result = generator.run(prompt="a lighthouse at dawn, watercolor", aspect_ratio="16:9")
print(result["images"][0])
```

The integration test runs a real generation and needs `IMAGINE_API_KEY` set; it is skipped without one.
