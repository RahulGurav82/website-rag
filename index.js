import dotenv from "dotenv";
import * as cheerio from "cheerio";
import axios from "axios";
import OpenAI from "openai";
import { encoding_for_model } from "tiktoken";
dotenv.config();
const openai = new OpenAI({
  apiKey: process.env.OPENAI_API_KEY,
});

import { ChromaClient } from "chromadb";
const WEB_COLLECTION = `WEB_SCRAPED_DATA_COLLECTION-2`;

const chromaClient = new ChromaClient({
  host: "localhost",
  port: 8000,
  ssl: false,
});


const heartbeat = await chromaClient.heartbeat();

console.log("ChromaDB Connected Successfully!");
console.log("Heartbeat:", heartbeat);

function normalizeUrl(url) {
  const parsed = new URL(url);

  parsed.hash = "";
  parsed.search = "";

  if (parsed.pathname === "/index.html") {
    parsed.pathname = "/";
  }

  return parsed.href;
}

async function getWebCollection() {
  return await chromaClient.getOrCreateCollection({
    name: WEB_COLLECTION,
    embeddingFunction: null,
  });
}
async function scrapeWebPage(url = "") {
  try {
    const { data } = await axios.get(url, {
      timeout: 15000,
      headers: {
        "User-Agent": "Mozilla/5.0",
      },
    });

    const $ = cheerio.load(data);
    console.log("HTML length:", data.length);
    console.log("Page title:", $("title").text());
    console.log("Body HTML length:", $("body").html()?.length || 0);
    console.log("Body text length:", $("body").text().trim().length);
    console.log("Content type:", typeof data);
    $("script, style, noscript, iframe, svg").remove();

    const head = $("title").text().trim();
    const body = $("body").text().replace(/\s+/g, " ").trim();

    const internalLinks = [];

    $("a[href]").each((_, el) => {
      const link = $(el).attr("href");

      if (!link) return;

      const parsedUrl = new URL(link, url);

      if (
        parsedUrl.origin === new URL(url).origin &&
        ["http:", "https:"].includes(parsedUrl.protocol)
      ) {
        const normalizedUrl = normalizeUrl(parsedUrl.href);

        if (!internalLinks.includes(normalizedUrl)) {
          internalLinks.push(normalizedUrl);
        }
      }
    });

    return { head, body, internalLinks };
  } catch (error) {
    console.error("Scraping failed:", url);
    console.error("Status:", error.response?.status);
    console.error("Status Text:", error.response?.statusText);
    console.error("Final URL:", error.response?.request?.res?.responseUrl);
    console.error("Error:", error.message);

    throw error;
  }
}

function chunkTextByTokens(text, chunkSize = 500) {
  if (typeof text !== "string") {
    throw new TypeError("text must be a string");
  }

  if (!Number.isInteger(chunkSize) || chunkSize <= 0) {
    throw new Error("Chunk size must be a positive integer");
  }

  const encoding = encoding_for_model("text-embedding-3-small");

  try {
    const tokens = encoding.encode(text);
    const chunks = [];

    for (let i = 0; i < tokens.length; i += chunkSize) {
      const chunkTokens = tokens.slice(i, i + chunkSize);
      const chunkText = encoding.decode(chunkTokens);

      chunks.push(new TextDecoder().decode(chunkText));
    }

    return chunks;
  } finally {
    encoding.free();
  }
}

async function generateVectorEmbeddings({ text }) {
  const embedding = await openai.embeddings.create({
    model: "text-embedding-3-small",
    input: text,
    encoding_format: "float",
  });

  return embedding;
}

async function insertIntoDB({ id, embedding, url, body = "", head = "" }) {
  const collection = await getWebCollection();

  await collection.upsert({
    ids: [id],
    embeddings: [embedding],
    metadatas: [
      {
        url,
        body,
        head,
      },
    ],
  });
}

const visitedUrls = new Set();

async function ingest(url = "") {
  const normalizedUrl = normalizeUrl(url);

  if (visitedUrls.has(normalizedUrl)) return;

  visitedUrls.add(normalizedUrl);

  console.log("Ingesting:", normalizedUrl);

  try {
    const { head, body, internalLinks } = await scrapeWebPage(normalizedUrl);

    if (!body || body.length < 50) {
      console.log("Skipping empty page:", normalizedUrl);
      return;
    }

    const bodyChunks = chunkTextByTokens(body, 1000);

    for (let i = 0; i < bodyChunks.length; i++) {
      const chunk = bodyChunks[i];

      const content = `Page: ${head}\n\n${chunk}`;

      const embedding = await generateVectorEmbeddings({
        text: content,
      });

      await insertIntoDB({
        id: `${encodeURIComponent(normalizedUrl)}-chunk-${i}`,
        embedding: embedding.data[0].embedding,
        url: normalizedUrl,
        body: chunk,
        head,
      });
    }

    console.log(`Ingested: ${normalizedUrl} | Chunks: ${bodyChunks.length}`);

    for (const link of internalLinks) {
      await ingest(link);
    }
  } catch (error) {
    console.error(`Failed: ${normalizedUrl}`, error.message);
    visitedUrls.delete(normalizedUrl);
  }
}

async function chat(question = "") {
  const questionEmbedding = await generateVectorEmbeddings({
    text: question,
  });

  const collection = await getWebCollection();

  const result = await collection.query({
    nResults: 5,
    queryEmbeddings: [questionEmbedding.data[0].embedding],
    include: ["metadatas", "distances"],
  });

  const records = result.metadatas[0] || [];

  console.log("\nRetrieved documents:");

  records.forEach((item, index) => {
    console.log({
      rank: index + 1,
      title: item.head,
      url: item.url,
      preview: item.body.substring(0, 200),
      distance: result.distances[0][index],
    });
  });

  const context = records
    .filter((item) => item.body?.trim())
    .map(
      (item) => `Page: ${item.head}\nURL: ${item.url}\nContent: ${item.body}`,
    )
    .join("\n\n");

  if (!context) {
    console.log("No relevant website content found.");
    return;
  }

  const response = await openai.chat.completions.create({
    model: "gpt-4o",
    messages: [
      {
        role: "system",
        content: `
You are the official Tungsten Fitness Club website support assistant.

Answer questions using the supplied website context.
Do not invent services, prices, facilities, or branch information.
If the answer is unavailable in the context, clearly say so.
`,
      },
      {
        role: "user",
        content: `Question: ${question}\n\nContext:\n${context}`,
      },
    ],
  });

  console.log("\nAnswer:");
  console.log(response.choices[0].message.content);
}

// await ingest("https://dummywebsite.com");

await chat("who is ... ?");
