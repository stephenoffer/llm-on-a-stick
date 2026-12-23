# The demo app

```bash
stickllm-demo                 # opens the window
stickllm-demo --no-window     # prints the link instead
stickllm-demo --port 8770     # on a fixed port; the default is any free one
```

![Gemma 3 1B on the stick in the demo, guessing ahead from the conversation](demo.png)

The conversation sits in the middle. The model picker opens from the model's name at the
top, and a performance panel you can hide runs down the right.

## Model picker

All 23 models, grouped by family, with size, LMArena rating and whether the weights are
on disk. Selecting one shows how its architecture differs from a plain Llama and lets
you choose how to run it: the device, the context length, guessing (off, from the chat,
or a draft model), and for streamed models int4 or int8 and tokens per pass.

## Chat

Replies stream in as Markdown, and words the model confirmed from guesses are
highlighted as they arrive. Each reply ends with its token count, time, decode speed
and tokens per pass. Reloading the page brings back the turns the model still has in
context. A bar under the message box shows how full the context is.

## Performance panel

The top row has decode speed, seconds and tokens per pass, and the device's temperature
if it has a sensor. Below it:

- a stacked bar per pass, split by where the time went, in the stages the backend
  names (on the stick: matmuls on the SHAVE cores or the compute engine, unpacking
  quantized weights, elementwise work, norms, and USB plus host);
- a strip that lights each layer as its weights stream through;
- the last pass's guesses;
- the bytes each pass moves over the device's link.

A backend you add shows up in the picker, and the panel shows as much as it reports;
[Adding hardware](adding-hardware.md#make-it-shine-in-the-demo) lists what to set.

## Privacy and safety

The window is a Chrome app window if Chrome is installed, else a browser tab. The server
listens on 127.0.0.1 only and opens the window on a one-time link that sets an HttpOnly,
SameSite=Strict session cookie. Every other request needs that cookie and a 127.0.0.1
`Host`, and POSTs need a same-origin `Origin`, so other web pages can't drive your
hardware. The page's content security policy lets it load nothing from anywhere but the
demo's own server.

Quitting (the Quit button or Ctrl-C) waits for the pass in flight, because killing a
process mid-inference can hang a device; the stick is one that hangs.
