# Sign Assets

Place sign language image/video clips here, matching the filenames referenced
in `src/sign_speech_translator/data/sign_mapping.json`.

Expected layout:

```
data/sign_assets/
├── hello.mp4
├── thank_you.mp4
├── yes.mp4
├── no.mp4
├── please.mp4
├── help.mp4
├── sorry.mp4
├── goodbye.mp4
└── letters/
    ├── a.png
    ├── b.png
    └── ... (one per alphabet letter, for fingerspelling fallback)
```

Supported formats: `.png`, `.jpg`, `.jpeg` for static signs/letters, and
`.mp4`, `.avi`, `.mov` for signs that involve motion.

These media files are not included in this repository (see `.gitignore`) to
keep it lightweight. Source them from a licensed sign-language dataset, or
record your own clips, and update `sign_mapping.json` accordingly.
