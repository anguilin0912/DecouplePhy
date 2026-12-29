import json,sys,subprocess
out=subprocess.check_output(['python3','/root/work/analyze_events.py',sys.argv[1],sys.argv[2]])
j=json.loads(out)
print([(e['id'], int(e['detected']), e['n_alarms'], e['n_attack_points']) for e in j['events']])
