"""
Convert README.md to a standalone HTML report with embedded images.
"""

import os
import re
import base64
import markdown


def img_to_base64(path):
    if not os.path.exists(path):
        return None
    with open(path, 'rb') as f:
        data = base64.b64encode(f.read()).decode('utf-8')
    ext = path.rsplit('.', 1)[-1].lower()
    mime = {'png': 'image/png', 'jpg': 'image/jpeg', 'jpeg': 'image/jpeg', 'gif': 'image/gif'}.get(ext, 'image/png')
    return f"data:{mime};base64,{data}"


def convert():
    with open('README.md', 'r', encoding='utf-8') as f:
        md_text = f.read()

    # Replace image paths with base64 data URIs
    def replace_img(match):
        alt = match.group(1)
        path = match.group(2)
        b64 = img_to_base64(path)
        if b64:
            return f'![{alt}]({b64})'
        return match.group(0)

    md_text = re.sub(r'!\[([^\]]*)\]\(([^)]+)\)', replace_img, md_text)

    html_body = markdown.markdown(md_text, extensions=['tables', 'fenced_code', 'toc'])

    html = f"""<!DOCTYPE html>
<html lang="zh-CN">
<head>
<meta charset="UTF-8">
<meta name="viewport" content="width=device-width, initial-scale=1.0">
<title>生成模型可视化实验：DDPM vs Flow Matching</title>
<style>
  body {{
    font-family: -apple-system, BlinkMacSystemFont, 'Segoe UI', 'PingFang SC', 'Hiragino Sans GB', 'Microsoft YaHei', sans-serif;
    max-width: 960px;
    margin: 0 auto;
    padding: 2rem;
    line-height: 1.8;
    color: #333;
    background: #fafafa;
  }}
  h1 {{ border-bottom: 3px solid #2c3e50; padding-bottom: 0.5rem; color: #2c3e50; }}
  h2 {{ border-bottom: 2px solid #3498db; padding-bottom: 0.3rem; color: #2c3e50; margin-top: 2.5rem; }}
  h3 {{ color: #34495e; margin-top: 2rem; }}
  h4 {{ color: #7f8c8d; }}
  img {{ max-width: 100%; height: auto; border: 1px solid #ddd; border-radius: 8px; margin: 1rem 0; box-shadow: 0 2px 8px rgba(0,0,0,0.1); }}
  code {{ background: #f0f0f0; padding: 2px 6px; border-radius: 3px; font-size: 0.9em; }}
  pre {{ background: #2c3e50; color: #ecf0f1; padding: 1rem; border-radius: 8px; overflow-x: auto; line-height: 1.5; }}
  pre code {{ background: none; color: inherit; padding: 0; }}
  table {{ border-collapse: collapse; width: 100%; margin: 1rem 0; }}
  th, td {{ border: 1px solid #ddd; padding: 0.6rem 1rem; text-align: left; }}
  th {{ background: #3498db; color: white; }}
  tr:nth-child(even) {{ background: #f2f2f2; }}
  blockquote {{ border-left: 4px solid #3498db; margin: 1rem 0; padding: 0.5rem 1rem; background: #eef6fc; }}
  em {{ color: #7f8c8d; }}
  a {{ color: #3498db; text-decoration: none; }}
  a:hover {{ text-decoration: underline; }}
  .toc {{ background: #fff; border: 1px solid #ddd; border-radius: 8px; padding: 1rem 2rem; margin: 1rem 0; }}
  hr {{ border: none; border-top: 1px solid #ddd; margin: 2rem 0; }}
</style>
</head>
<body>
{html_body}
<footer style="text-align: center; color: #aaa; margin-top: 3rem; padding-top: 1rem; border-top: 1px solid #eee;">
  Generated from DDPM &amp; Flow Matching visualization experiments on MNIST
</footer>
</body>
</html>"""

    with open('report.html', 'w', encoding='utf-8') as f:
        f.write(html)
    print(f"HTML report saved to report.html ({os.path.getsize('report.html') / 1024 / 1024:.1f} MB)")


if __name__ == '__main__':
    convert()
