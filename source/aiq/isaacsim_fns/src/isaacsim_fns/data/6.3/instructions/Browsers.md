# Browsers

Source: Isaac Sim 6.3.0 documentation (https://docs.isaacsim.omniverse.nvidia.com/6.3.0/)

- Browsers
- Content Browser
- SimReady Content Browser Search Extension Tutorial

<!-- page: utilities/browsers | Browsers -->

# Browsers

Developer Reference

Use **Window > Browsers > Content** to browse assets and **Materials** to browse materials. Content provides access to the S3-hosted Isaac Sim asset catalog. For optional retrieval with an optimization profile, see [Retrieve assets from the Script Editor](Digital_Twin.md).

---

<!-- page: utilities/content_browser | Content Browser -->

# Content Browser

The Content Browser is the main browser for Isaac Sim content. It is accessible from the **Window > Browsers > Content** tab.

## User Interface

You can browse and load the Isaac Sim Asset Cards under the **Isaac Sim** folder in the Directory Navigator.

Refer to the [Content Browser](https://docs.omniverse.nvidia.com/extensions/latest/ext_core/ext_content-browser.html) Omniverse documentation for more details.

---

<!-- page: utilities/tutorial_search_extension | SimReady Content Browser Search Extension Tutorial -->

# SimReady Content Browser Search Extension Tutorial

Tutorial

**SimReady Asset Search** helps you find assets in the Content Browser. You can search a local folder by file name. You can also search an S3 bucket by typing what you want in plain language. When you pick an asset, you can read its SimReady metadata without leaving Isaac Sim.

This tutorial covers the following topics:

- [Prerequisites](Browsers.md)
- [Open the Search Panel](Browsers.md)
- [Choose a Search Mode](Browsers.md)
- [Set the Search Root](Browsers.md)
- [Run a Search](Browsers.md)
- [Read the Results](Browsers.md)
- [View SimReady Metadata](Browsers.md)
- [Examples](Browsers.md)

## [Prerequisites](Browsers.md)

Before you start, make sure that you have:

- The latest Omniverse Kit and the `omni.simready.content.browser` extension.
- Access to a local asset folder, an S3 bucket, or both.

This tutorial assumes that you know the basics of [SimReady](https://github.com/NVIDIA/simready-foundation) and the [Content Browser](Browsers.md).

## [Open the Search Panel](Browsers.md)

The Content Browser toolbar holds a **Search Filters** label, immediately right of **Import**. Next to that label is the mode list.

To open the panel, pick any mode other than **Disabled**. The **SimReady Asset Search** panel then docks to the right of the Content Browser.

You can also right-click a folder in the tree and select **AssetSearch here**. This entry appears only for folders inside the search root.

To close the panel, set the mode back to **Disabled**. The Content Browser then restores its own search field.

## [Choose a Search Mode](Browsers.md)

The mode sets where you search and what you can type. Choose one from the mode list in the toolbar:

| Mode | Where It Searches | What You Enter |
| --- | --- | --- |
| **Disabled** | Nowhere. SimReady search is off. | Nothing. |
| **Natural Language** | A remote USD Search service. | A plain-language query, such as `knife`. |
| **File Index** | A local folder. | Text that matches part of a file path. |

## [Set the Search Root](Browsers.md)

Every search starts from a base folder. The panel names it at the top, next to **Search root**.

- In **Natural Language** mode, the root is fixed. Pick a folder inside it to narrow the search.
- In **File Index** mode, pick the folder that you want to search.

While the panel looks up the root, it shows `Resolving storage...`. If the lookup fails, it shows **Search Unavailable** and a **Retry** button. Click **Retry** to try again.

## [Run a Search](Browsers.md)

To run a search:

1. Open the panel, then choose a mode.
2. Type your filter text.
   - In **Natural Language** mode, type a **Search Query**.
   - In **File Index** mode, type a **Name**.
3. In **File Index** mode, click **Index Files**.
4. Click **Search**.

The Content Browser then lists the assets that match.

### Index Local Files

The search can only find local files that it has indexed. Local indexes live in memory, so they are lost when you close Isaac Sim. Click **Index Files** to index the chosen folder and its subfolders.

A folder is indexed once per session. Clicking **Index Files** again on that folder, or on a folder inside it, does nothing. So files you add later do not show up in results. To pick them up, restart Isaac Sim and index the folder again.

**Natural Language** mode does not need this step.

### Set Search Parameters

In **Natural Language** mode, the panel shows a **Search parameters** frame. It holds two options:

- **Relevance cutoff** sets the lowest match score to keep, from 0 to 1. A score of 1 is a perfect match, and 0 is no match. The default is `0.4`. Raise the cutoff for stricter results.
- **Return latest version** shows only the newest version of each asset. It is off by default.

**File Index** mode has no search parameters.

## [Read the Results](Browsers.md)

Results appear in the Content Browser. A card is named `<file>-<version>`, such as `apple-1.10.0`, so two versions of one asset do not share a card. An asset with no version in its path keeps its plain file name. Hover over a card to read the full asset URL.

**Natural Language** mode returns at most 64 assets. Pick a folder inside the search root to narrow a search that reaches this limit.

### Relevance Scores

Each result card shows a relevance score in its top-right corner, rounded to one decimal place. The color tells you how strong the match is:

| Color | Score |
| --- | --- |
| Green | Greater than 0.8. A strong match. |
| Orange | Greater than 0.4. A partial match. |
| Red | 0.4 or lower. A weak match. |

To drop weak matches, raise **Relevance cutoff** in the **Search parameters** frame.

### Search Results Fields

The **Search Results** frame reports what the search did:

| Field | What It Tells You |
| --- | --- |
| **Assets found** | How many assets matched, and how long the search took. |
| **Versions hidden** | How many older versions **Return latest version** left out. |
| **Query parsed by LLM** | Whether a model read your query. |
| **Unmapped constraints** | Parts of your query that the search could not apply. |
| **Service endpoint** | The search service that answered the query. |
| **Index location** | The storage that the search read from. |

## [View SimReady Metadata](Browsers.md)

Pick an asset to read its SimReady metadata. The **SimReady metadata** frame in the Content Browser details pane shows the SimReady data from the asset’s USD file. The frame opens by default.

Each row names one field and its value. Plain fields come first, and groups come after them. Click a group to open or close it. This keeps large groups, such as variants and validation results, out of your way until you need them.

Drag the edge of the details pane to widen it. A wide pane fits long values on one line.

When the frame has no data to show, it shows a short message instead:

| Message | What It Means |
| --- | --- |
| `Select an asset to see its SimReady metadata.` | You have not picked an asset yet. |
| `Loading...` | Isaac Sim is still reading the metadata. |
| `No SimReady metadata.` | The asset carries no SimReady metadata. |
| `Failed to load.` | The metadata could not be read. The message names the error. |

## [Examples](Browsers.md)

### Find a Local Robot Asset by Name

To list every local asset whose path contains “Fanuc”:

1. Choose **File Index** for the mode.
2. Pick the local folder in the tree.
3. Type `Fanuc` for **Name**.
4. Click **Index Files**.
5. Click **Search**.

### Find an S3 Asset by Description

To find knives in an S3 bucket:

1. Choose **Natural Language** for the mode.
2. Pick a folder inside the search root to narrow the search.
3. Type `knife` for **Search Query**.
4. Optional: open **Search parameters** and raise **Relevance cutoff** to `0.8` to keep only strong matches.
5. Click **Search**.

[Back to Gallery View](https://docs.isaacsim.omniverse.nvidia.com/6.3.0/learn/gallery_view.html)
