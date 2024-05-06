*Please Note*: This page is still IN TODO.

## How it works

```mermaid
stateDiagram-v2
    [*] --> WebsiteContent: extract
    WebsiteContent --> EditorContent: auto-convert into Markdown format
    EditorContent --> Translation: propt for translate
    EditorContent --> Summary: prompt to summarize
    EditorContent --> CreativeWriting: prompt to re-phrase
    Translation --> EditorContent: reintegrate
    Summary --> EditorContent: reintegrate
    CreativeWriting --> EditorContent: reintegrate
    EditorContent --> Archive: save in archive
    EditorContent --> History: new revision per change
    History --> EditorContent: restore from history
```