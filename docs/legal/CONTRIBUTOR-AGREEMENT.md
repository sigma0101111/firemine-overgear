# firemine Contributor Agreement, version 1.0

You accept this agreement when you propose a change to firemine or overgear. The first part says it in plain words, the
second precisely. If the two differ, the second counts.

## In plain words

- What you wrote stays yours. You can use it anywhere else, as you like.
- You let the project use it for ever: publish it, change it, and pass it on under the project's licence, under a later
  licence of the project, and in permissions that the maintainer gives to others, **paid ones included**. You are not
  paid for it.
- You say that you may give it: you wrote it, or you have the right to pass it on, and your employer has nothing
  against it.
- If a part comes from somebody else, you say whose it is and under which licence.
- Your name and mail address stay in the history of the project, in public, for good. Use a name and an address that
  you are happy to see there.
- Nobody has to take your change, and nobody can hold you responsible for it.

## Precisely

**1. Words.** "The project" is firemine with overgear, in the repository that this file is part of. "The maintainer" is
the licensor named in the file NOTICE and whoever takes over the licensor's rights in the project. "Contribution" is
everything that you send to the project to become a part of it: code, documents, data, pictures.

**2. Copyright.** You keep the copyright of your contribution. You grant the maintainer a worldwide, perpetual,
irrevocable, non-exclusive, royalty-free licence to reproduce, change, translate, publish, distribute, perform and
display the contribution and works based on it, in every form, and to license it to others, with the right to
sublicense. This includes licensing it (a) under the terms that the project has when you send it, (b) under other or
later terms that the maintainer chooses for the project, open source ones or not, and (c) in separate permissions given
to single persons or companies, free or paid.

**3. Patents.** You grant the maintainer, and everyone who receives the project from the maintainer, a worldwide,
perpetual, irrevocable, non-exclusive, royalty-free licence under those patent claims that you can license and that are
infringed by your contribution alone, or by your contribution together with the project as it was when you sent it.

**4. What you state.** You state, for each contribution, that:

1. you made it, or you have the right to grant the licences above;
2. if your employer, your school or a client has rights in what you make, they have allowed you to contribute it or
   have given up those rights;
3. every part that is the work of somebody else is named, with its source and its licence, in the text of the proposal
   and in THIRD_PARTY.md; such a part stays under its own licence, and sections 2 and 3 cover only what you can grant;
4. if a program that writes code or text made a substantial part of it, you say so, and you have read and understood
   what you send;
5. it holds no password, no key and no personal data of anybody but your own name and address.

**5. Changes to the files of other projects.** Where THIRD_PARTY.md says that a file is under another project's licence
(a patch to an engine, for example), your contribution to that file is given under that licence as well, and the
licences of sections 2 and 3 apply as far as that licence permits.

**6. Your name.** Your contribution is recorded with the name and the address that you give in the commit. You agree
that this record is public and is kept for as long as the project exists, and that it is the credit you are owed.
Rights of authors that the law does not let anyone give up are not touched.

**7. No duty.** The maintainer does not have to use a contribution. One that is taken in goes in as its author made it; later
changes to it are commits of their own, and it may be removed again. You give it as it is, without a guarantee of any
kind, as far as the law allows.

**8. This version.** The agreement that you accept is the version that you name. A later version applies only to
contributions with which you accept it.

## How you accept it

Every commit has a line with the author's own name and address, which `git commit -s` writes:

```
Signed-off-by: Your Name <you@example.org>
```

and at least one commit of each author has this line, just above it:

```
Contributor-Agreement: firemine 1.0
```

In place of the second line, a pull request may hold the sentence, ticked by its author:

> - [x] I accept the firemine Contributor Agreement 1.0

`Signed-off-by` means here that the statements of section 4 are true for that commit. It is not the Developer
Certificate of Origin of the Linux Foundation, which uses the same line: that text speaks of open source licences, and
the licence of this project is not one.
