import os
import sys
import json
import urllib.request
import ssl

ctx = ssl.create_default_context()
ctx.check_hostname = False
ctx.verify_mode = ssl.CERT_NONE

headers = {'User-Agent': 'Mozilla/5.0'}

def inspect_github_repos():
    repos = ['PDA-Mut-Pred', 'PDA-PreD', 'PRA-Mut-Pred', 'PRA-Pred']
    results = {}
    for repo in repos:
        print(f"=== Checking Harinikannan98/{repo} ===")
        for branch in ['main', 'master']:
            url = f"https://api.github.com/repos/Harinikannan98/{repo}/git/trees/{branch}?recursive=1"
            try:
                req = urllib.request.Request(url, headers=headers)
                with urllib.request.urlopen(req, context=ctx, timeout=10) as resp:
                    data = json.loads(resp.read().decode())
                    results[repo] = data.get('tree', [])
                    for item in results[repo]:
                        print(f"  [{branch}] {item['path']} ({item['type']}, {item.get('size')} bytes)")
                    break
            except Exception as e:
                # print(f"  Branch {branch} error: {e}")
                pass
    return results

if __name__ == '__main__':
    inspect_github_repos()
