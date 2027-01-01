# Security

## How to report a problem

Use the button "Report a vulnerability" of the [Security page](https://github.com/sigma0101111/firemine-overgear/security/advisories/new): only the maintainer reads it.
Please do not open a public issue for something that could be used against people before
it is fixed.

Say what you found, in which commit, how to repeat it, and what somebody could do with it. Leave out personal data,
keys, and files of others. You get an answer when the maintainer has read it; one person looks after this project in
their free time, so there is no promised time and no reward. If you want, you are named in the fix.

Only the newest commit of `main` is looked after. There are no older versions with fixes of their own.

A problem in an engine itself (llama.cpp, Strata, stable-diffusion.cpp, ComfyUI) belongs to that project, unless one of
firemine's patches causes it.

## What firemine is made for

firemine is made for **one trusted user on their own computer**. Please judge a report, and your own setup, by that:

- The engines are separate programs that firemine starts and treats as black boxes: HTTP servers on the loopback
  address of the same computer. Most of them have no password there. Every program that runs on that computer, under any
  account, can reach them.
- The launcher listens on loopback as well. It refuses another address unless a key is set, and it checks the `Host` and
  `Origin` headers against web pages that try to reach it. It is not made to face the internet, and it has no
  protection between several users of the same computer.
- It has no wall between itself and the models, the workflows and the settings: they are taken as the user's own. A
  model file from a source that you do not trust is read by large C++ and Python programs with your rights.
- The build scripts download the source code of other projects at fixed commits, change it with patches and compile it.
  Whoever runs them trusts those projects. One exception: on a system without the Vulkan and SPIR-V headers, the
  Khronos Group's repositories are taken as they are on that day. Your distribution's packages avoid it.
- overgear lets a language model propose changes to code and runs them after its checks. Its walls lower the risk of an
  accident. They are not a promise against a hostile model.

Within these limits, reports are welcome about, for example: a web page that can give orders to the launcher, a way
past the key when one is set, a file name or a model header that makes the launcher run a command, a build script that
takes something else than the commit it names, and a way to get past `scripts/pr-intake`.
