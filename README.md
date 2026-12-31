<!--
SPDX-FileCopyrightText: 2026 ghykk

SPDX-License-Identifier: MIT
-->

# castorwheel

Mirrors the Python packages you name, and everything they need, into a plain directory. Snapshot the directory, carry the difference across the airgap, and serve it with any web server.

## Design goals

1. **Mirror what is named, and everything it needs.** Not all of PyPI: the packages you name, their dependencies, their optional dependencies and their build tools, from the lowest version anything asks for upward, for the Python versions and platforms you list.
2. **Serve only what is held.** Every page is rewritten to list exactly the files in the mirror, so a client can never resolve to something that is not there.
3. **Switch over atomically.** A sync builds the complete index of every upstream off to the side, then puts it in service in one step. Readers and snapshots see the whole previous index or the whole new one, never a mixture. An interrupted or failed sync changes nothing that is served. See [Atomic switch-over](#atomic-switch-over).
4. **Stay a plain directory.** Files are written once and never change, and a sync only adds to the mirror, so a snapshot is consistent and the difference between two snapshots is the new files and a few small pages. Only `prune --delete` removes anything, and it too leaves a consistent directory at every moment.
5. **One index per upstream.** PyPI and each PyTorch build keep their own index, as pip and uv expect.

## Use

    uv tool install .            # or: pip install .
    cp castorwheel.example.toml castorwheel.toml

    castorwheel plan               # what would be added, why, and how large it is
    castorwheel sync               # download, then switch the whole index over in one step
    castorwheel verify --resolve   # check the files, then have uv resolve every requirement on every target

To add a package, add a line to the configuration and run `sync` again. Files already mirrored are never removed by a sync, even if they disappear upstream. `sync` lists those.

A sync only ever adds: it never takes a file off a page and never removes one, so that what resolved yesterday resolves today and a lock file that holds a file's address still installs. Making the mirror smaller is a command of its own:

    castorwheel prune              # list what the configuration no longer asks for, and its size
    castorwheel prune --delete     # remove it

Its main use is a Python version that reached its end of life. Take the version out of `[targets]`, or leave `python = "supported"` to do so by itself, and `prune` finds every file that no configured target can install any more: the wheels built for that version, and whole releases that require it. Wheels that later versions can use too, such as `abi3` and pure Python ones, stay. The same holds for a platform taken out of the targets. No request is made: the decision comes from the configuration and the mirror's own pages, and since no target that is left could ever be given such a file, nothing they resolve to changes.

`prune` also finds files that no page lists. Those are the files of a package that moved to another index, and files that a sync which did not switch left in place for the next one, which would then fetch them again.

`--delete` first switches to a new generation whose pages no longer list the files, the way a sync switches, and only then removes them, so no page a client is given names a file that is gone. Earlier generations list them and are removed as well. If it is stopped partway, the mirror still passes `verify` and the next `prune --delete` removes the rest. A later sync does not bring the files back. Run it when no client needs those files any more: a lock file made for the Python version that left will not install from this mirror afterwards. While a sync is writing, `--delete` ends with status 1 and removes nothing, and a `--delete` that is stopped keeps a sync out until it has really stopped removing. `prune` refuses when `verify` would find an index's pages damaged, or `current` leading nowhere, since pages that are missing say nothing about what they listed. That includes a project whose HTML and JSON pages name different files or give different Python requirements for one, as when a copy brought only one of the two up to date, and a JSON page whose name or hash for a file does not belong to the file's address: a file that either page still gives a client is not one to remove.

It refuses too when an index holds files and the generation in use has no list of projects for it. That is what a copy looks like that lost the index's pages on the way, and what an index looks like that no sync has published yet, and in neither case do the pages say which files are still wanted. Every index a sync publishes has its list, an empty one where it serves nothing, so an index that is meant to be empty is never taken for one of those. A mirror made before this rule gets the lists at its next sync.

If the index has served packages, put its pages back from a complete copy of that generation before you sync or prune. Do not sync first. A sync keeps what an index served by reading the pages that are there, so without them a release that has since left the upstream index is not listed again, and since the sync writes a new list, the next `prune` no longer refuses and lists that release's files for removal. A sync is the way forward only for an index that was never published or that you know served nothing. An index you took out of the configuration gets no pages from a sync at all, so for it the copy is the only way. Either way, run `prune` without `--delete` afterwards and read what it lists.

`--delete` also refuses on a system without `fcntl` file locks, which is Windows. Nothing there keeps a sync out while files are removed, and a sync's files are unlisted from when it places them until it switches. `prune` without `--delete` works everywhere.

What `prune` does not do yet: it leaves a package you took out of the configuration, and versions below a minimum you raised later, because telling those apart from what something still needs takes the indexes' own pages.

`verify` needs no network and no uv. It reads each index's list of projects and fails when a listed project lacks either of its pages, when its HTML and JSON pages do not send a client to the same files, by address and hash, or do not say the same of a file (the Python it requires, whether it is withdrawn, the hash of its metadata), when the JSON page gives a file a name or a hash that does not belong to its address, or when a page names a file that is absent or of the wrong size. A project that the list does not name fails as well if either of its pages is there, since a client that asks for it by name is still given that page. `--hashes` also reads every file and compares its hash. It fails too when `current` is missing, is not a link, or points to a generation that is not there, because nothing is served from such a directory. `sync` refuses such a mirror too and changes nothing: without the link it would take the mirror for a new one and clear its generations away. Its message gives the `ln -s` command that puts the link back. A first sync that was stopped, even just before its switch, is simply taken up again. An index that nothing was published to is sound and passes, as long as it holds no files. One that holds files and has no list of projects in the generation in use fails, as it makes `prune` refuse, and the message gives the same way back: the pages from a complete copy first, and a sync only for an index that never served anything. Run it on a copy of the mirror to see that the copy is whole.

`verify --resolve` checks every requirement in the configuration, as written, on every target, and each extra on the newest version that target can install. It reads the same pages, so where one of them cannot be read it names that page among the problems with the files and does not go on to this check. It fails when the mirror cannot satisfy one, and names the requirement and the target. A requirement that the upstream index itself could not serve at the last sync, such as a Linux-only package on Windows, is listed as skipped. `--strict` turns those into failures, and `--every-version` also checks each mirrored version. uv is given the indexes a client would have: the default one, and the index that owns a name wherever one does. A package on PyPI that needs torch is therefore resolved with torch from its PyTorch index. With several CUDA builds it is resolved once for each build, never with two at once, and a failure names the build.

A withdrawn (yanked) file stays in the mirror, marked as withdrawn, and a client passes it over. The check does the same, so a requirement that only withdrawn files could meet fails. The exception is the one clients make: a requirement that names one version and nothing else, such as `radio==1.0` or `radio===1.0`, is checked on a withdrawn wheel of exactly that version, and uv then holds the wheel to its dependencies like any other. `radio==1.0` accepts `1.0+cu1` where that stands, and not where it is withdrawn. `radio==1.*`, `radio>=1.0,<=1.0` and `radio==1.0,>=0.5` do not name a version in that sense. Two requirements for one package that apply to the same target are given to uv as two lines, as you wrote them, so `radio==1.0` beside `radio>=0.5` still names the version. `--every-version` leaves out a withdrawn version that no requirement names.

To check an extra, or a version with `--every-version`, the check pins the version itself, as `radio[x]==1.0`. uv is held to exactly that version: by itself `==1.0` also takes a local build such as `1.0+cu1`, which uv prefers, so each of the two is checked on its own. The pin also follows the requirement it was made from: unless your requirement names that version, uv is kept from reading a withdrawn wheel of it, and the extra is checked on the wheel a client with your requirement would be given. Typed by hand, `radio[x]==1.0` does name the version, so uv can then answer differently from the check.

Clients differ on `===`. pip compares what follows it with the version as text, so `radio===1.0.0` does not match 1.0. uv compares the two as versions, so it does. `sync` and `verify --resolve` both take a version that either client would: `radio===1.0.0` mirrors 1.0 and passes the check, which asks uv. pip still refuses it, from this mirror as from PyPI.

uv can only be asked about systems it has a name for, and the newest of those has glibc 2.40. A target with a newer glibc, such as Debian 13 with 2.41, is asked for as 2.40. So that a wheel built for 2.41 still counts there, uv then reads a temporary copy of the pages, kept in `state` for the length of the check, in which the wheels that the target installs and 2.40 does not carry the tag of 2.40. Where a release has such a wheel, the copy lists one wheel of all those with a tag for the target: the one uv would read if it could be asked about the target itself, which depends on the Python version too. Otherwise uv, seeing the same glibc on two wheels, would go by the build number, which it looks at last, or by which wheel the page lists first. Where that wheel is withdrawn, the copy lists a second one, the wheel uv would read of those that are not: uv reads a withdrawn wheel only for a requirement that names its version with `==`.

uv picks a wheel by its tags and only then looks at the Python that wheel asks for. A release whose preferred wheel wants a newer Python than the target has therefore fails for that target, even where another of its wheels would install, and pip would install that one. The check reports what uv finds, on every target alike. A wheel built for a glibc newer than the target's still fails, and the mirror itself is not touched.

One run of `verify` reads one generation, from the first file to the last requirement, so the files of one generation are never set beside the dependencies of the next. A sync or a prune that switches meanwhile does not disturb it. If the generation being read is cleared away, or a prune removes files it lists, a check that then finds a fault is made again from the start on the generation in use, and only that one is reported. After three such checks it stops and says the mirror kept changing, without calling it sound or faulty.

`plan` does not touch the mirror. It does download source archives into `state`, because their build requirements are only written inside them, and `sync` then reuses them.

### Output and exit status

Results go to standard output, and the log goes to standard error. Give `-c FILE` and the other general options before the command: `castorwheel -c mirror.toml sync`. `--mirror DIR` is one of them. It names the mirror directory in place of the one in the configuration file, which is how a copy is checked: `castorwheel --mirror /media/transfer/mirror verify --hashes`. `verify` starts by printing the directory it checks, and fails when that directory is not there.

- On a terminal the log is styled with rich. Through a pipe, in a file, under cron or journald, it is plain lines with no escape sequences and nothing redrawn. `--plain` forces that on a terminal too.
- `--syslog` sends the log to the system log instead. `-q` logs only warnings and errors, and `-v` logs more.
- `plan --json` prints the plan as JSON, alone on standard output.
- Exit status 0 means success. 1 means a failed download, a failed check or a problem with the configuration. 2 means the command line was wrong.

## What gets mirrored

- **One lowest version per package, for the whole mirror.** Each requirement found accepts some oldest version. The lowest of those is where the package starts, and every later version is mirrored too. A requirement that names no lowest version, such as a plain `numpy` or `numpy<3`, accepts the first release there is, so it brings every release. A release that has only a source archive counts like any other, and a newer wheel does not stand in for it. The requirements of every version kept are then followed in the same way. The mirror does not work out which versions a client will take, because that depends on everything the client installs together. It keeps them all, so that a client which changes only its index gets the same versions as before, wherever your configuration allows them. That costs disk space, and `[minimums]` is the way to bring it down.
- **A minimum you set is final.** With `flask>=3`, nothing can bring Flask 2 back. If something does ask for it, `plan` reports the gap. Use `[minimums]` to do the same for packages you did not name.
- **A requirement with a marker limits only the targets it applies to.** `"numpy<2; python_version < '3.13'"` beside `"numpy>=2; python_version >= '3.13'"` mirrors old releases for one Python and new ones for the other. Requirements that apply to the same target must all hold there, and `plan` reports the gap when they cannot. A requirement whose marker fits none of your targets mirrors nothing, and `plan` says so. `verify --resolve` uses the same rule: it checks each requirement on the targets it applies to, and where several apply to one target it also checks them as one, so two that each pass with a different version still fail together. A marker on `python_full_version` can apply to some patch releases of a Python and not to others. Such a requirement counts on the target if any patch release needs it, and two requirements are only held together on the releases they share: `"numpy==1.26.4; python_full_version < '3.13.2'"` beside `"numpy==2.1.0; python_full_version >= '3.13.2'"` mirrors both and reports no conflict. A target does not say which release of Windows or of the Linux kernel its clients run, so a marker on `platform_release` or `platform_version`, yours or a dependency's, counts wherever some release could meet it, and pins for two different releases are not held together. On the targets and patch releases that no requirement for a package applies to, the package is free. It is still mirrored from the oldest version one of your requirements accepts, and not from the oldest release there is, until a dependency asks for it. Then it is mirrored for those targets from the oldest version the dependency accepts, like any other package. An entry in `[minimums]` for the package still holds. `verify --resolve` asks uv about the first patch release a requirement applies to, and names that release in what it reports. When nothing mirrored can be installed on that release and a later one can, it asks about the later one. Where it checks one version by itself, for an extra or for every version, it asks about a release that can install that version.
- **Extras:** all of them for packages you name, and only the ones asked for further down.
- **Files:** only wheels that one of your targets can install. A source archive is kept when some target has no wheel for that version, along with the tools to build it. A withdrawn wheel does not count as one there, because a client only reads it for a requirement that names its version. Nor does a wheel count for the patch releases of a Python that its `Requires-Python` leaves out, when the source archive is for those too.
- **Metadata:** pages list only files the mirror holds. Wheel metadata, sizes and Python limits are filled in when an index leaves them out, as PyTorch's does.

New names deserve a look before they cross the airgap: old releases sometimes depend on misspelled or abandoned names that anyone could register.

## When a dependency is uncertain

What a package needs cannot always be read without running its build script, which castorwheel never does. A dependency that is missed that way leaves no trace in the mirror: a client only locks an older version than it would upstream, or fails. So `plan` and `sync` say where they had to assume something, and why.

| Kind | What is uncertain | In the mirror |
| --- | --- | --- |
| `unreadable` | The metadata of a file could not be read. | What it needs may be missing |
| `hidden` | A source archive states no dependencies, but its build script names some. | May be missing |
| `unparsed` | A dependency is written in a form that cannot be parsed. uv refuses such a release altogether. | Not followed |
| `address` | A dependency is given as `name @ https://...`. | The package of that name on the index, not the file at that address |
| `extra` | An extra is asked for that no mirrored version has. | What it would bring is not known |
| `build` | A build asks for more than the archive declares, by `setup_requires` or because its build backend adds tools of its own. | The build may fail |
| `conditional` | A source archive lists dependencies, and its build script looks at the system. | Those for another system may be missing |
| `undeclared` | A source archive states no dependencies and shows no sign of any. Most have none. | Probably complete |
| `undecided` | The condition of a dependency has no answer, such as `sys_platform ~= 'linux'`. | Mirrored to be safe |
| `system` | A dependency goes by `platform_release` or `platform_version`, which a target does not say. | Mirrored to be safe |

`hidden`, `conditional`, `undeclared` and `unreadable` are about releases for which the mirror has no readable wheel, or about the one file that is named. Where a release has a wheel, its metadata is taken to speak for the source archive too, as uv does. `hidden`, `conditional` and `setup_requires` come from looking for words in `setup.py` and `setup.cfg`. They are signs and not proof, and a script can hide a dependency without any.

**This reports, and never blocks.** Nothing here keeps a sync from publishing or changes an exit status. Each sync writes what is uncertain about the releases its pages list to `current/<upstream>/uncertain.json`, a list of entries with `project`, `kind`, `detail` and `versions`. The list is empty when nothing is uncertain, and the file is absent for an index that was last synced before this was recorded. `plan --json` has the same entries under `uncertain`, with the index in front of the project's name. Where a package is missing, name it in the configuration.

An entry stays for as long as the mirror lists a file of the release, even once upstream has taken the release down or a raised minimum leaves it out of the sync, because clients are still given it. With `sync --partial`, files that could not be fetched are not on the pages, so they neither add an entry nor settle one. Such an entry is kept as it was written, for the targets of that time, and goes when `prune --delete` takes the release off the pages. `plan` does not list it, as it is about what a sync would read. `extra` entries name no version and are about what is asked for now.

`verify --resolve` lists the `system` entries as not checked. uv can only be asked about another platform with an empty release and version, so a gap there would go unseen, and a requirement that no real system has can fail. A failure that goes through such a package says so, and still counts as a failure. An `uncertain.json` that cannot be read is named, and everything else is still checked: what uv could not be asked is then not known.

## Cool-down

Most malicious releases, whether of a new package or slipped into a known one, are noticed and taken down within days. A cool-down keeps the mirror that far behind its indexes:

    [cooldown]
    days = 7
    security-fixes = true

    [cooldown.packages]
    my-own-package = 0

A file is mirrored only once it has been on its index for that long, going by the upload time the index gives for it. The mirror is planned as if every page had been read that many days ago: a release that is newer is not there yet, and neither is a wheel that was added last night to a release from last year. Nothing of such a file is fetched. `plan` and `sync` list what is waiting and until when, and the next sync after that takes it. Without `[cooldown]`, or with `days = 0`, nothing waits.

- **What the mirror already serves stays.** Raising the cool-down later takes nothing back.
- **A package or an index can have its own.** `[cooldown.packages]` gives days for single packages, and `cooldown-days` in an `[upstream.NAME]` or in `[pytorch]` gives them for an index. The package's setting wins over the index's, and that over the general one.
- **A file without an upload time waits.** It cannot be shown to be old enough. This is what uv's `exclude-newer` does too. PyPI gives the time for every file, and PyTorch's indexes give it for torch, torchvision and torchaudio, though not for the copies of other packages they carry. An index that gives none, or a server that answers with HTML that leaves it out, has everything new held back, and `plan` says so under its own heading. Set `cooldown-days = 0` for such an index if you trust it as it is.
- **The pages the mirror serves keep each file's upload time**, so a client can apply an `exclude-newer` of its own on top.

A requirement that only a waiting version can meet, such as `flask>=3.3` three days after 3.3 came out, is reported by `plan` as a gap, with the date the version is through. So is a requirement that is met for some targets and not yet for others: when the wheel for the newest Python was added to a release later than the rest, `plan` names the target that is still waiting and the date its first file is through. `verify --resolve` fails on it until then, because the mirror does not hold what the configuration asks for.

### Security fixes

Waiting a week for every release also means waiting a week for the fix to a vulnerability that is already public. With `security-fixes = true`, which is the default, such a fix is taken at once.

No index marks a release as a security fix, and nothing in a package's own metadata does. What exists is the advisory: PyPI lists, for each release, the published vulnerabilities that affect it, and each of those names the versions it was fixed in. The data is that of [OSV](https://osv.dev/), which gathers GitHub's reviewed advisories and those of the [PyPA advisory database](https://github.com/pypa/advisory-database). So for a version inside its cool-down, castorwheel asks PyPI about the newest earlier release that is not waiting, and lets the new one through only if an advisory against that earlier version names exactly this version as its fix. One request is made for each such version, to `https://pypi.org/pypi/<project>/<version>/json`, and `plan` and `sync` list every version let through with the CVE it fixes.

What this does and does not give:

- **The advisory decides, not the release.** A release cannot declare itself a fix. Someone who has taken over a package's upload rights would also need an advisory published against the package that names their release, and an upload cannot bring that about.
- **It covers fixes whose advisory is out.** In a sample of 131 fixes in 15 widely used packages, GitHub published the advisory within a day of the release for half, and within seven days for three quarters. The rest came later than a week, and those wait out the cool-down like any other release. A fix that is never given an advisory waits too. Each sync asks again, so a fix passes on the first sync after its advisory appears.
- **Only the named version passes.** A release that follows a fix waits, unless it is itself named as the fix for something in the one before.
- **Pre-releases stay out of it.** One never passes, and no release is measured against one. A new 6.1 that an advisory names beside 6.0.8 therefore waits, since 6.0.8 is the fix for whoever has 6.0. It passes only when no earlier line has a fix of its own.
- **What passes is the release as it was made:** the files uploaded within six hours of the version's first. A file added to the version later, such as a wheel for a newer Python, waits like any new file. So does anything added once the mirror has taken the version, even inside those six hours, even if the index has taken its files down since, and even if `prune --delete` has removed them from the mirror: a sync writes each fix it takes into `fixes.json`, next to the index's pages. Otherwise whoever can upload to a package could add a file to any version an advisory once named, and have it taken at once.
- **A mirror can only go by what it has served.** One that never held a version cannot tell a release that was taken down and put up again from a new one, and takes it for the release it is named as.
- **What a fix needs is not let through with it.** If it requires a version of another package that is still waiting, `plan` reports the gap.
- **Only PyPI is asked.** The question carries the package's name, so no other index is asked unless you give an address for it: `advisories = "https://host/pypi/"` in its `[upstream.NAME]`, for a proxy that passes PyPI's JSON API on. `advisories = ""` asks nothing for an index. An answer that cannot be fetched lets nothing through and fails nothing.

## Several indexes

Each `[upstream.*]` becomes its own directory and its own index. Names under `owns` are served from that index and never from the others. Everything else goes to the one upstream without an `owns` list.

That holds for a mirror that already exists too. If you give a name to another index, say by adding a PyTorch index to a mirror that had torch from PyPI, the next sync takes the package's pages off the index that lost it, so no client is offered two different builds. `plan` lists such packages beforehand and `sync` lists them as it does it. The pages leave the old index only once an index that owns the name has the package to serve. Until then they stay, and both commands say so each time, because something still mirrored may need the package. The files themselves stay where they were, so a lock file that holds their addresses still installs. They are no longer listed, and only `castorwheel prune --delete` removes them.

This keeps clients from choosing the wrong PyTorch. The PyPI mirror never contains torch, so `--extra-index-url` has only one place to find it.

### PyTorch

List the CUDA versions to mirror. Each becomes its own index, `pytorch-cu134`, `pytorch-cu135` and so on, read from `download.pytorch.org`:

    [pytorch]
    cuda = ["13.4", "13.5"]
    packages = ["torch>=2.16", "torchvision>=0.29.2", "torchaudio>=2.11.1"]

- `torch`, `torchvision` and `torchaudio` are owned by these indexes, so the PyPI mirror never holds them. PyPI's own torch is one particular CUDA build (13.2 for torch 2.16.0 on Linux, and CPU-only on Windows). To have that build, add its version to `cuda`.
- Other packages are not owned. PyTorch's indexes also carry copies of some, such as triton, but not for every platform, and PyPI has them all.
- Name versions that belong together. torchvision 0.29.0 needs torch 2.14, so `torchvision>=0.29` next to `torch>=2.16` leaves a requirement nothing can satisfy, and `plan` says so.
- A package that a build does not have yet is reported by `plan` and skipped. CUDA 13.5 had no torchaudio 2.11.1 in December 2026.
- For CPU builds or another index, write an `[upstream.NAME]` entry with `url`, `packages` and `owns`.

Measured in December 2026 for torch 2.16.0:

| What | Size |
| --- | --- |
| CUDA 13.5, Python 3.13, Ubuntu 24.04 x86_64, with five minimums set | 60 projects, 16.5 GB |
| CUDA 13.4 and 13.5, five Pythons, six platforms | 96 projects, 119.7 GB |
| CUDA 13.2, 13.4 and 13.5, five Pythons, six platforms | 101 projects, 139.1 GB |

Most of that is not PyTorch. The NVIDIA libraries on PyPI are about 400 MB per version and platform, and every version from the lowest one needed is kept: nvidia-cublas alone is 32 GB. `[minimums]` is the way to bring it down.

## Serve

Serve `mirror/current`, the link that always points at the generation in use. `nginx.conf` is a complete example. Any static web server that follows symbolic links works, but one that ignores the `Accept` header serves HTML only, and uv's `exclude-newer` needs the JSON pages. Keep the address stable, because uv writes full file addresses into lock files.

With uv:

    [[tool.uv.index]]
    name = "pypi"
    url = "http://mirror.example/pypi/simple/"
    default = true

    [[tool.uv.index]]
    name = "pytorch"
    url = "http://mirror.example/pytorch-cu135/simple/"
    explicit = true

    [tool.uv.sources]
    torch = { index = "pytorch" }
    torchvision = { index = "pytorch" }

With pip, name one PyTorch index at a time:

    pip install --index-url http://mirror.example/pypi/simple/ \
        --extra-index-url http://mirror.example/pytorch-cu135/simple/ torch

## Atomic switch-over

The mirror directory looks like this:

    mirror/
      current -> generations/000042         what is served: a symbolic link
      generations/000042/pypi/simple/...    the pages of every index, as of one sync
      generations/000042/pypi/files -> ../../../pypi/files
      generations/000041/...                the generation before, kept for readers still on it
      pypi/files/<ab>/<sha256>/<file>       the files themselves, written once and never changed
      pytorch-cu135/files/...
      .lock                                 held by the one sync that is writing

A sync works in three steps.

1. It downloads the files that are missing. Nothing that is served changes.
2. It writes the pages of every index into a new generation, beside the one in use. Pages that did not change are hard links to the previous generation, so this is small.
3. It replaces `current` with a link to the new generation. That is a single rename, and it is the only step a reader can see.

What follows from that:

- At every moment, `current` is one complete index: the one from before the sync or the one after it. This holds across every index in the mirror, so a new torch and the PyPI packages it needs appear together.
- A sync that is interrupted, at any point, changes nothing that is served. The next run clears what it left behind.
- One sync writes to a mirror directory at a time, whatever state directory each works from. A second one ends at once with status 1 and changes nothing. Where the system has no file locks, a sync that finds `current` moved by another one stops before its own switch. `plan` and `verify` only read, and run at any time.
- An index you take out of the configuration keeps its pages and files in every later generation. Lock files hold its addresses, so nothing that was served goes away by a sync. `prune` treats it as it does every other index.
- `prune --delete` is the one thing that removes. It switches the same way, to a generation that no longer lists what it is about to remove, and removes afterwards, so the pages in service never name a file that is gone. It then keeps only that generation.
- A sync with a failed download does not switch. It exits 1 and the mirror keeps serving the previous generation. Run it again, or pass `--partial` to switch without the files that failed.
- A file is published only after what it requires has been read and followed. When a wheel's metadata file cannot be fetched, the requirements are read from the wheel itself. When nothing about it can be fetched while dependencies are being worked out, the file counts as failed even if its download succeeds later: the sync does not switch, and the next run reads the requirements from the copy already in place. `--partial` leaves such a file out.
- A sync that finds nothing new makes no generation and writes nothing.
- Any snapshot of the directory is a consistent index. To be sure it also holds everything you configured, take it after `castorwheel sync` exits 0 and `castorwheel verify --resolve` passes.

To carry the mirror across an air gap and know that what arrived is the generation someone approved, see [docs/air-gap-transfer.md](docs/air-gap-transfer.md). It is an optional recipe that signs a list of the mirror's contents with your own signing tool and checks it, with `verify --hashes`, before the receiving side switches.

`keep-generations` sets how many generations stay on disk, 2 unless you say otherwise. A generation is only pages, a few megabytes even for a large mirror. After `prune --delete` only the one in use is left, because the earlier ones list files that are gone.

Two things to know. The directory needs a file system with symbolic links, and copies of it must keep them, as `zfs send` and `rsync -a` do. And the switch is atomic on disk, but a client that is in the middle of an install makes several requests, and those that arrive after the switch get the new pages. Nothing it is told about will be missing, because a sync never removes a file. The exception is `prune --delete`: a client that read a page just before it, and is installing for a Python version or platform you took out of the targets, can ask for a file that has since been removed. A client that must see one generation from start to finish can use `http://mirror.example/generations/000042/pypi/simple/` if you serve the whole directory, for as long as that generation is kept.

## Layout of the code

- `walk.py`, `pages.py`, `dists.py`, `doubts.py`, `systems.py`, `targets.py`: the rules. No network and, apart from opening a downloaded archive, no disk.
- `net.py`, `store.py`, `sync.py`, `prune.py`: asyncio HTTP, the directory with its generations and the switch, the steps of a sync, and what a prune finds and removes. Disk work stays off the event loop: aiofiles for reading and for writing downloads, and a worker thread for each write that must be synced and renamed into place.
- `verify.py`, `config.py`: checking and settings.
- `cli.py`, `report.py`, `output.py`: the typer command line, how outcomes are worded, and where text goes.

## Development

    uv sync                                   # the tool and its development tools
    uv run pytest                             # in-memory index, no network. A few tests need uv on the PATH
    uv run ruff check && uv run ruff format --check
    uv run mypy src parity
    uv run reuse lint                         # every file carries its licence

CI names each GitHub Action by the commit of a release, with the release in a comment beside it, and installs one stated uv in every job. Dependabot proposes newer actions each week (`.github/dependabot.yml`). The uv version is the `UV_VERSION` line at the top of `ci.yml` and `parity.yml` in `.github/workflows`: raise both by hand, and raise the `uv_build` range in `pyproject.toml` with it when the minor version changes.

### Lock parity

A client that changes only its index to the mirror should get the same `uv.lock`. `parity/parity.py` measures how often that holds for real projects:

    uv run python parity/parity.py              # every project in parity/projects.toml
    uv run python parity/parity.py jupyterlab   # one of them

For each project it plans and publishes a mirror of what the project requires, locks the project with uv from upstream and from that mirror, and compares the versions, the dependencies and their markers. Addresses and lists of files are left out, since a mirror has its own. The score is the number of projects whose locks are identical, and the number of packages locked just the same.

- **It reports and does not block.** A difference leaves the exit status at 0. It is 1 only when nothing could be measured.
- **New releases are not differences.** Every index page is fetched once a run, and the planner and both locks read that copy. A project that uv cannot lock from upstream either, or whose lock ended over a failed request, is listed as not measured and is left out of the score. The report says how many those are.
- **No wheel is stored.** Pages and metadata are made as a sync makes them. If uv asks for a file itself, it is sent on to upstream.
- **What it does not cover.** Both sides see the releases of the last two years, the last three versions of each package from before that, and whatever a project pins. Following all of history takes hours (`--years 0` does it). The mirror holds only the extras the project asks for, and no cool-down or `[minimums]`. Each project is locked for Python 3.13 on Linux x86_64 and Windows.

`.github/workflows/parity.yml` runs it every Monday, and by hand from the Actions tab. Each run shows its report as the job summary and keeps it, with the scores of all runs before it, in the `lock-parity` artifact. In a report, "Not in the mirror" names the versions uv chose upstream that the mirror lacks. Start there: a package that differs with nothing in that column was changed by another one.

The code is licensed under MIT. See `LICENSES/MIT.txt`.

## Limits

- CPython only, without free-threaded builds. Windows, manylinux x86_64 and aarch64; no macOS or musl.
- Some old source-only releases reveal their dependencies only when their build script runs. The tool never runs it, and lists them instead: see [When a dependency is uncertain](#when-a-dependency-is-uncertain).
- A first sync takes a while, because of the request limit below.

## Being a good client

PyPI enforces no rate limit today, but its [API guide](https://docs.pypi.org/api/) asks clients to identify themselves, to use ETags, and not to send thousands of requests within minutes. It may block those that do.

- Every request to a host waits its turn: 4 per second by default, set by `requests-per-second`. Downloads count too.
- When a host answers "slow down" (429 or 503 with `Retry-After`), all requests to that host pause until the time it names.
- A project page is asked for at most once in ten minutes, and then with its ETag, so an unchanged page costs one small request.
- Metadata and package files are fetched once, and a repeat sync asks only for the pages. Some indexes put another file at an address they have used. The page then gives another hash for it, and that file and its metadata are fetched again.
- The `User-Agent` is `castorwheel/<version>`, plus your `contact` setting if you give one.

The first sync needs about two requests for every file mirrored. At the default that is 2,000 files in roughly 17 minutes.
