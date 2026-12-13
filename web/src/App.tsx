import { NavLink, Route, Routes } from 'react-router-dom'
import Landing from './pages/Landing'
import Desk from './pages/Desk'
import Replay from './pages/Replay'
import Fleet from './pages/Fleet'
import Lab from './pages/Lab'
import Method from './pages/Method'

const links: [string, string][] = [['/desk', '01 Desk'], ['/replay', '02 Replay'], ['/fleet', '03 Fleet'], ['/lab', '04 Lab'], ['/method', '05 Method']]

export default function App() {
  return (
    <>
      <header className='nav'>
        <NavLink to='/' className='logo'>GRIDWISE</NavLink>
        <nav className='links'>
          {links.map(([to, name]) => (
            <NavLink key={to} to={to} className={({ isActive }) => 'label' + (isActive ? ' active' : '')}>{name}</NavLink>
          ))}
        </nav>
      </header>
      <Routes>
        <Route path='/' element={<Landing />} />
        <Route path='/desk' element={<Desk />} />
        <Route path='/replay' element={<Replay />} />
        <Route path='/fleet' element={<Fleet />} />
        <Route path='/lab' element={<Lab />} />
        <Route path='/method' element={<Method />} />
        <Route path='*' element={<Landing />} />
      </Routes>
      <footer className='site-footer'>
        <p>Dataset: LEAD 1.0 (Gulati and Arjunan, 2022). License and redistribution terms are unverified. All rights remain with the dataset authors. See the Method page.</p>
        <p>Replay of held-out data, not live</p>
      </footer>
    </>
  )
}