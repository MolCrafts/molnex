// Pass the local HTML and the plan file produced by check_sizes.py --save.
"use strict";
const {chromium} = require("playwright-core");
const fs = require("node:fs");
const {resolve} = require("node:path");
const {pathToFileURL} = require("node:url");
const {createHash} = require("node:crypto");

(async () => {
  const data = fs.readFileSync(process.argv[3]);
  const rows = JSON.parse(data);
  if (rows.length !== 28665) throw Error("Incomplete plans");
  const browser = await chromium.launch({
    executablePath: process.env.CHROME, headless: true,
    args: ["--disable-dev-shm-usage"]
  });
  try {
    const page = await browser.newPage();
    await page.goto(pathToFileURL(resolve(process.argv[2])).href);
    for (let i=0; i<rows.length; i+=700) {
      await page.evaluate(group => {
        for (const [elements,mode,keys,count,bytes] of group) {
          document.getElementById("profile").value = mode;
          selectElements(elements);
          const read = id => document.getElementById(id).textContent;
          if (read("total") !== count.toLocaleString("en-US") ||
              read("files") !== keys.join("  ·  ") ||
              read("nfiles") !== keys.length+" 个文件 · "+(bytes/1048576).toFixed(2)+" MiB") {
            throw Error("Different plan for "+elements+" "+mode);
          }
        }
      }, rows.slice(i, i+700));
    }
    console.log(JSON.stringify({
      browser:browser.version(),plans:rows.length,
      sha256:createHash("sha256").update(data).digest("hex"),
      checked:["files","parameters","MiB"]
    }, null, 2));
  } finally {
    await browser.close();
  }
})().catch(error => { console.error(error);process.exitCode = 1; });
