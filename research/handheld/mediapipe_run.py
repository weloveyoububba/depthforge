import sys,json,time,subprocess,os
from playwright.sync_api import sync_playwright as P
d=sys.argv[1];n=len(os.listdir(f'frames/{d}'))
srv=subprocess.Popen(['python3','-m','http.server','8321'],stdout=subprocess.DEVNULL,stderr=subprocess.DEVNULL);time.sleep(1.5)
try:
 with P() as p:
  b=p.chromium.launch(args=['--use-gl=swiftshader','--enable-unsafe-swiftshader','--ignore-gpu-blocklist']);g=b.new_page();er=[];g.on('pageerror',lambda e:er.append(str(e)[:300]))
  g.goto('http://localhost:8321/index.html');g.evaluate('window.ready');t=time.time();out=[]
  for i in range(1,n+1):out.append(g.evaluate(f"run('frames/{d}/{i:03d}.jpg')"))
  print('frames',n,'secs',round(time.time()-t,1),'with hand',sum(1 for o in out if o),'errors',er[:2]);json.dump(out,open(f'/home/claude/real/inhand/{d}_hands.json','w'))
finally:srv.kill()
