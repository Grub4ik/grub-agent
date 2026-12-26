import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import Mock,patch
from grub.memory import FactMemory, MemoryError

class MemoryTests(unittest.TestCase):
 def setUp(self):
  self.temp=tempfile.TemporaryDirectory();self.addCleanup(self.temp.cleanup)
  self.path=Path(self.temp.name)/'profile'/'memory.md';self.m=FactMemory(self.path)
 def llm(self,text):
  client=Mock();client.chat_messages.return_value=({'content':json.dumps({'action':'UPDATE','text':text})},.01);return client
 def test_restart_and_permissions(self):
  self.m.save('# Profile\n- Owns printer',self.m._revision())
  self.m.begin_turn('hello')
  other=FactMemory(self.path)
  self.assertEqual(other.read(),self.m.read());self.assertEqual(len(other.pending),1)
  self.assertEqual(self.path.stat().st_mode&0o777,0o600)
 def test_no_change_retains_profile_and_consumes_batch(self):
  for i in range(10):self.m.begin_turn(str(i))
  llm=Mock();llm.chat_messages.return_value=({'content':'{"action":"NO_CHANGE"}'},0)
  self.m._analyse(llm);self.assertEqual(self.m.pending,[]);self.assertFalse(self.path.exists())
 def test_failed_analysis_keeps_pending(self):
  self.m.begin_turn('hello');self.m._analyse(self.llm(''))
  self.assertEqual(len(FactMemory(self.path).pending),1)
 def test_update_and_backups_restore(self):
  for i in range(7):self.m.save(str(i),self.m._revision())
  self.assertEqual(len(self.m._backups()),5)
  self.m.restore(self.m._backups()[0]);self.assertEqual(self.m.read(),'1')
 def test_concurrent_revision_rejected(self):
  revision=self.m._revision();self.m.save('new',revision)
  with self.assertRaises(MemoryError):self.m.save('stale',revision)
 def test_hard_limit_and_empty_rejected(self):
  for text in ('','x'*3001):
   with self.assertRaises(MemoryError):self.m.save(text,self.m._revision())
 def test_atomic_failure_retains_original(self):
  self.m.save('old',self.m._revision())
  with patch('grub.memory.os.replace',side_effect=OSError('disk error')):
   with self.assertRaises(OSError):self.m.save('new',self.m._revision())
  self.assertEqual(self.m.read(),'old')
 def test_explicit_forget_purges_backups_and_pending(self):
  self.m.save('old',self.m._revision());self.m.begin_turn('Забудь old')
  self.m.update(self.llm('remaining'),'forget old')
  self.assertEqual(self.m.pending,[]);self.assertFalse(self.m._backups())
 def test_clear_requires_actual_user_confirmation(self):
  self.m.save('old',self.m._revision());llm=Mock()
  self.assertEqual(self.m.update(llm,'очисти память')['status'],'confirmation_required')
  self.assertEqual(self.m.read(),'old')
  self.m.begin_turn('да');self.m.update(llm,'очисти память')
  self.assertEqual(self.m.read(),'');llm.chat_messages.assert_not_called()
 def test_compaction(self):
  llm=self.llm('x'*2401)
  llm.chat_messages.side_effect=[({'content':json.dumps({'action':'UPDATE','text':'x'*2401})},0),({'content':'{"text":"compact"}'},0)]
  self.m.update(llm,'remember');self.assertEqual(self.m.read(),'compact')
 def test_interval_and_disabled(self):
  for i in range(9):self.m.begin_turn(str(i))
  with patch('grub.memory.threading.Thread') as thread:
   self.m.schedule(Mock());thread.assert_not_called()
   self.m.begin_turn('ten');self.m.schedule(Mock());thread.assert_called_once()
  self.m.auto=False;self.m.begin_turn('ignored');self.assertEqual(len(self.m.pending),10)
 def test_model_truncation_rejected_by_real_client_contract(self):
  from grub.llm import OllamaClient, OllamaError
  client=OllamaClient()
  with patch.object(client,'_request',return_value={'message':{'content':'{"action":"NO_CHANGE"}'},'done_reason':'length'}):
   with self.assertRaises(OllamaError):self.m.update(client,'remember')
  self.assertFalse(self.path.exists());client.close()
 def test_profile_injected_on_first_request_after_restart(self):
  from grub.llm import OllamaClient
  self.m.save('A private test profile',self.m._revision())
  client=OllamaClient();client.memory=FactMemory(self.path)
  with patch.object(client,'_request',return_value={'message':{'content':'Hello'},'done_reason':'stop'}) as request:
   client.chat_messages([{'role':'user','content':'hello'}])
  self.assertTrue(any('A private test profile' in m['content'] for m in request.call_args.args[2]['messages']))
  client.close()

class HybridMemoryTests(MemoryTests):
 def test_initiative_tool_receives_original_user_evidence(self):
  from grub.tools.memory import update_memory
  self.m.begin_turn('Мой долгосрочный проект — домашний робот.')
  client=self.llm('# Profile\n- Builds a home robot')
  before=list(self.m.pending)
  result=update_memory(self.m,client,'Save the user project')
  self.assertEqual(result['status'],'updated')
  self.assertEqual(self.m.pending,before)
  payload=json.loads(client.chat_messages.call_args.args[0][-1]['content'])
  self.assertEqual(payload['user_messages'][0]['user'],self.m.user_instruction)
  self.assertEqual(len(FactMemory(self.path).pending),1)
 def test_early_update_does_not_reset_interval(self):
  for i in range(9):self.m.begin_turn(str(i))
  before=self.m.state_path.read_bytes()
  self.m.update(self.llm('New fact'),'Save fact')
  self.assertEqual(self.m.state_path.read_bytes(),before)
  self.m.begin_turn('tenth')
  with patch('grub.memory.threading.Thread') as thread:
   self.m.schedule(Mock());thread.assert_called_once()
 def test_identical_update_is_no_change_without_backup(self):
  self.m.save('A fact',self.m._revision());mtime=self.path.stat().st_mtime_ns
  result=self.m.update(self.llm('A fact'),'Save same fact')
  self.assertEqual(result['status'],'no_change')
  self.assertEqual(self.path.stat().st_mtime_ns,mtime);self.assertEqual(self.m._backups(),[])
 def test_unsolicited_deletion_still_denied(self):
  from grub.tools.memory import update_memory
  self.m.begin_turn('Расскажи о Python')
  with self.assertRaises(ValueError):update_memory(self.m,Mock(),'forget the profile')
 def test_tool_commit_invalidates_background_even_for_no_change(self):
  import threading
  for stale in ('stale profile',None):
   with self.subTest(stale=stale):
    m=FactMemory(Path(self.temp.name)/str(stale)/'memory.md')
    for i in range(10):m.begin_turn(str(i))
    captured=threading.Event();release=threading.Event()
    def propose(*args):
     if threading.current_thread().name=='test-background':
      captured.set();release.wait(3);return stale
     return 'new profile'
    with patch.object(m,'_proposal',side_effect=propose):
     worker=threading.Thread(target=m._analyse,args=(Mock(),),name='test-background')
     worker.start();self.assertTrue(captured.wait(2))
     try:m.update(Mock(),'save new fact')
     finally:release.set()
     worker.join(3)
    self.assertFalse(worker.is_alive());self.assertEqual(m.read(),'new profile')
    self.assertEqual(len(m.pending),10)
 def test_tool_rebases_once_on_fresh_profile(self):
  import threading
  captured=threading.Event();release=threading.Event();seen=[];errors=[]
  def propose(llm,current,instruction,messages):
   seen.append(current)
   if len(seen)==1:
    captured.set();release.wait(3);return 'stale tool profile'
   return current+'\n- New tool fact'
  def tool():
   try:self.m.update(Mock(),'save fact')
   except Exception as exc:errors.append(exc)
  with patch.object(self.m,'_proposal',side_effect=propose):
   worker=threading.Thread(target=tool);worker.start();self.assertTrue(captured.wait(2))
   try:self.m.save('Automatic fact',self.m._revision())
   finally:release.set()
   worker.join(3)
  self.assertEqual(errors,[]);self.assertEqual(seen,['','Automatic fact'])
  self.assertEqual(self.m.read(),'Automatic fact\n- New tool fact')
 def test_debug_source_result_and_time_without_profile(self):
  with self.assertLogs('grub.memory',level='DEBUG') as logs:
   self.m.update(self.llm('private-profile-123'),'save fact')
   self.m._analyse(self.llm('private-profile-123'))
  output='\n'.join(logs.output)
  self.assertIn('source=tool result=updated duration=',output)
  self.assertIn('source=automatic result=no_change duration=',output)
  self.assertNotIn('private-profile-123',output)
 def test_correction_updates_without_dropping_old_pending_entries(self):
  from grub.tools.memory import update_memory
  self.m.begin_turn('Old fact')
  self.m.begin_turn('Поправка: я продал старый принтер, обнови память.')
  before=list(self.m.pending)
  result=update_memory(self.m,self.llm('New printer'),'Remove obsolete printer and update current printer')
  self.assertEqual(result['status'],'updated');self.assertEqual(self.m.pending,before)
 def test_automatic_payload_distinguishes_older_messages_from_current_profile(self):
  self.m.begin_turn('Old printer')
  self.m.save('New printer',self.m._revision())
  client=Mock();client.chat_messages.return_value=({'content':'{"action":"NO_CHANGE"}'},0)
  self.m._analyse(client)
  payload=json.loads(client.chat_messages.call_args.args[0][-1]['content'])
  self.assertTrue(payload['user_messages'][0]['predates_profile'])
