# Image Tags

Markdown image tags must not be spoken as syntax. A standalone image
line should be announced with its alt text, and an inline tag should
reduce to its alt text.

![Sales chart for Q3](plots/q3.png)

The render pipeline is shown in the ![pipeline diagram](docs/pipeline.png)
above.

An image without alt text:

![](assets/logo.png)

Tags inside code blocks stay untouched by the renderers, and are skipped
entirely by speech, like any other code:

```
![example](inline.png)
```
